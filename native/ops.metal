// ============================================================================
// Modular, Model-Agnostic Metal Primitives Layer (`ops_*`)
// Composable single-command-buffer kernels shared across architectures
// (Inkling-2 / Inkling-2-Mini, Qwen, Mistral, and future models).
// Works identically on Metal 4.1 (Apple10 NAX) and Metal 3.2 (M1-M4).
// ============================================================================

// Safe fast-math tanh: clamps |x| <= 20 where tanh(20) == 1.0f to full FP32 precision,
// preventing Apple Metal -ffast-math exp(2x) Inf/Inf = NaN overflow for |x| > 44.36.
inline float ops_tanh(float x) {
    return tanh(clamp(x, -20.0f, 20.0f));
}

inline float ops_half_simd_sum(float v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

// Coalesced float4 device-to-device copy inside compute encoder (avoids blit switches & slab re-binds).
kernel void ops_copy_f32(device const float4 *src [[buffer(0)]],
                         device float4 *dst [[buffer(1)]],
                         constant uint &n4 [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid < n4) dst[gid] = src[gid];
}

// Byte-level device-to-device copy inside compute encoder (keeps Metal 4 inside single compute encoder).
kernel void ops_copy_u8(device const uchar *src [[buffer(0)]],
                        device uchar *dst [[buffer(1)]],
                        constant uint &n [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = src[gid];
}

struct OpsDenseParams {
    uint count;
    uint rows;
    uint cols;
    uint pad;
};

// High-occupancy K-split BF16 decode matvec for narrow-row / wide-K matrices
// (e.g. controller.down [64, 4608], router [128, 2304]): 4 SIMDs = 128 threads/row!
// Reads each BF16 weight row ONCE across count = 1..=8 tokens.
// When p.pad != 0, fuses deterministic on-the-fly RMSNorm via dot-product linearity (0 atomics!).
kernel void ops_dense_bf16_decode_k4(device const float *x [[buffer(0)]],
                                     device const ushort *w [[buffer(1)]],
                                     device float *y [[buffer(2)]],
                                     constant OpsDenseParams &p [[buffer(3)]],
                                     device const float *gamma [[buffer(4)]],
                                     device const float *norm_sq [[buffer(5)]],
                                     uint2 tgid [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)norm_sq;
    uint row = tgid.x;
    bool do_norm = (p.pad != 0u);
    uint t0 = tgid.y * (do_norm ? 8u : 16u);
    if (row >= p.rows || t0 >= p.count) return;
    uint n4 = p.cols >> 2;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x) + ulong(t0) * n4;
    device const ushort4 *w4 = reinterpret_cast<device const ushort4 *>(w + ulong(row) * p.cols);
    if (!do_norm) {
        threadgroup float sm_a[16][4];
        uint n = min(16u, p.count - t0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
        float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;
        for (uint j = tid; j < n4; j += 128u) {
            float4 fw = float4(as_type<bfloat4>(w4[j]));
            a0 += dot(fw, x4[j]);
            if (n > 1u)  a1  += dot(fw, x4[ulong(1u)  * n4 + j]);
            if (n > 2u)  a2  += dot(fw, x4[ulong(2u)  * n4 + j]);
            if (n > 3u)  a3  += dot(fw, x4[ulong(3u)  * n4 + j]);
            if (n > 4u)  a4  += dot(fw, x4[ulong(4u)  * n4 + j]);
            if (n > 5u)  a5  += dot(fw, x4[ulong(5u)  * n4 + j]);
            if (n > 6u)  a6  += dot(fw, x4[ulong(6u)  * n4 + j]);
            if (n > 7u)  a7  += dot(fw, x4[ulong(7u)  * n4 + j]);
            if (n > 8u)  a8  += dot(fw, x4[ulong(8u)  * n4 + j]);
            if (n > 9u)  a9  += dot(fw, x4[ulong(9u)  * n4 + j]);
            if (n > 10u) a10 += dot(fw, x4[ulong(10u) * n4 + j]);
            if (n > 11u) a11 += dot(fw, x4[ulong(11u) * n4 + j]);
            if (n > 12u) a12 += dot(fw, x4[ulong(12u) * n4 + j]);
            if (n > 13u) a13 += dot(fw, x4[ulong(13u) * n4 + j]);
            if (n > 14u) a14 += dot(fw, x4[ulong(14u) * n4 + j]);
            if (n > 15u) a15 += dot(fw, x4[ulong(15u) * n4 + j]);
        }
        #define K4N_SIMD(K) do { \
            a##K = simd_sum(a##K); \
            if (lane == 0u) sm_a[K][sg] = a##K; \
        } while (0)
        K4N_SIMD(0);
        if (n > 1u)  { K4N_SIMD(1); }
        if (n > 2u)  { K4N_SIMD(2); }
        if (n > 3u)  { K4N_SIMD(3); }
        if (n > 4u)  { K4N_SIMD(4); }
        if (n > 5u)  { K4N_SIMD(5); }
        if (n > 6u)  { K4N_SIMD(6); }
        if (n > 7u)  { K4N_SIMD(7); }
        if (n > 8u)  { K4N_SIMD(8); }
        if (n > 9u)  { K4N_SIMD(9); }
        if (n > 10u) { K4N_SIMD(10); }
        if (n > 11u) { K4N_SIMD(11); }
        if (n > 12u) { K4N_SIMD(12); }
        if (n > 13u) { K4N_SIMD(13); }
        if (n > 14u) { K4N_SIMD(14); }
        if (n > 15u) { K4N_SIMD(15); }
        #undef K4N_SIMD
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            for (uint t = 0u; t < n; ++t) {
                float tot = simd_sum(lane < 4u ? sm_a[t][lane] : 0.0f);
                if (lane == 0u) y[ulong(t0 + t) * p.rows + row] = tot;
            }
        }
        return;
    }
    threadgroup float sm_a[8][4];
    threadgroup float sm_sq[8][4];
    uint n = min(8u, p.count - t0);
    float eps = as_type<float>(p.pad);
    device const float4 *g4 = reinterpret_cast<device const float4 *>(gamma);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    for (uint j = tid; j < n4; j += 128u) {
        float4 fw = float4(as_type<bfloat4>(w4[j]));
        float4 gv = g4[j];
        #define K4_STEP(K) do { \
            float4 xv = x4[ulong(K) * n4 + j]; \
            s##K += dot(xv, xv); xv *= gv; \
            a##K += dot(fw, xv); \
        } while (0)
        K4_STEP(0);
        if (n > 1u) { K4_STEP(1); }
        if (n > 2u) { K4_STEP(2); }
        if (n > 3u) { K4_STEP(3); }
        if (n > 4u) { K4_STEP(4); }
        if (n > 5u) { K4_STEP(5); }
        if (n > 6u) { K4_STEP(6); }
        if (n > 7u) { K4_STEP(7); }
        #undef K4_STEP
    }
    #define K4_SIMD(K) do { \
        a##K = simd_sum(a##K); \
        if (do_norm) s##K = simd_sum(s##K); \
        if (lane == 0u) { sm_a[K][sg] = a##K; if (do_norm) sm_sq[K][sg] = s##K; } \
    } while (0)
    K4_SIMD(0);
    if (n > 1u) { K4_SIMD(1); }
    if (n > 2u) { K4_SIMD(2); }
    if (n > 3u) { K4_SIMD(3); }
    if (n > 4u) { K4_SIMD(4); }
    if (n > 5u) { K4_SIMD(5); }
    if (n > 6u) { K4_SIMD(6); }
    if (n > 7u) { K4_SIMD(7); }
    #undef K4_SIMD
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        for (uint t = 0u; t < n; ++t) {
            float tot = simd_sum(lane < 4u ? sm_a[t][lane] : 0.0f);
            float tsq = do_norm ? simd_sum(lane < 4u ? sm_sq[t][lane] : 0.0f) : 0.0f;
            if (lane == 0u) {
                if (do_norm) tot *= rsqrt(tsq / float(p.cols) + eps);
                y[ulong(t0 + t) * p.rows + row] = tot;
            }
        }
    }
}

struct OpsMultiAff4Params {
    uint count;
    uint cols;
    uint n_projs;
    uint total_tg_x;
    float norm_eps;
    float conv_inv_scale;
    uint has_conv;
    uint has_resid;
    uint has_copy;
    uint pad0;
    uint rows[8];
    uint tg_end[8];
    uint stream_idx[8];
    uint64_t x_addr[8];
    uint64_t gamma_addr[8];
    uint64_t norm_sq_addr[8];
    uint64_t w_addr[8];
    uint64_t s_addr[8];
    uint64_t b_addr[8];
    uint64_t y_addr[8];
    uint64_t conv_w_addr;
    uint64_t conv_state_addr;
    uint64_t resid_addr;
    uint64_t copy_dst_addr;
    uint64_t xh_addr;
    uint64_t xsum_addr;
};

struct OpsMultiPrepParams {
    uint count;
    uint cols;
    uint n_streams;
    float norm_eps;
    uint64_t x_addr[8];
    uint64_t gamma_addr[8];
};

struct OpsTreeMeta {
    uint tree_mode;    // 0 = linear causal, 1 = speculative tree
    char parents[16];  // parents[0] = -1, 0 <= parents[t] < t
    uchar depths[16];  // depths[0] = 0, depths[t] = depths[parents[t]] + 1
    ushort anc_mask[16]; // bit j set iff j is ancestor of t (including t itself)
};

// Pre-convert 1..8 unique (x, optional gamma) streams x 1..16 tokens into FP16 x_h and FP32 x_gsum ONCE
// using the EXACT same 128-thread deterministic inv_rms & 16-lane group-sum reduction as ops_affine4_multi_decode.
// Grid: (count, n_streams, 1), TG = 128 (4 SIMDs).
kernel void ops_multi_prep_xh(device half *x_h [[buffer(0)]],
                              device float *x_sum [[buffer(1)]],
                              constant OpsMultiPrepParams &p [[buffer(2)]],
                              uint2 tgid [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm_sq[4];
    uint t = tgid.x;
    uint s = tgid.y;
    if (t >= p.count || s >= p.n_streams) return;
    bool do_norm = (p.gamma_addr[s] != 0ul);
    uint cols4 = p.cols >> 2;
    uint ng = p.cols >> 6;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(p.x_addr[s]) + ulong(t) * cols4;
    device const float4 *g4 = do_norm ? reinterpret_cast<device const float4 *>(p.gamma_addr[s]) : x4;
    uint sub_sg = lane >> 4;
    uint sub_lane = lane & 15u;
    float inv_rms = 1.0f;
    if (do_norm) {
        float sq = 0.0f;
        for (uint g = sg * 2u + sub_sg; g < ng; g += 8u) {
            float4 v = x4[g * 16u + sub_lane];
            sq += dot(v, v);
        }
        sq = simd_sum(sq);
        if (lane == 0u) sm_sq[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 4u ? sm_sq[lane] : 0.0f);
            if (lane == 0u) sm_sq[0] = rsqrt(tot / float(p.cols) + p.norm_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_rms = sm_sq[0];
    }
    ulong row_idx = ulong(s) * p.count + t;
    device half4 *xh4 = reinterpret_cast<device half4 *>(x_h) + row_idx * cols4;
    device float *xs = x_sum + row_idx * ng;
    for (uint g = sg * 2u + sub_sg; g < ng; g += 8u) {
        uint j = g * 16u + sub_lane;
        float4 v = x4[j];
        if (do_norm) v *= g4[j] * inv_rms;
        xh4[j] = half4(v);
        float gs = ops_half_simd_sum((v.x + v.y) + (v.z + v.w));
        if (sub_lane == 0u) xs[g] = gs;
    }
}

// Zero-SRAM, zero-barrier, compile-time-specialized small-batch Affine 4-bit g64 multi-projection (N = 2..8):
// Reads pre-normed x_h & x_gsum directly from L1 cache, reads each weight row ONCE across N tokens,
// uses 2-row ILP for N <= 5 (halving L1 x_h loads!) and 1-row/SIMD for N = 6..8, matching ops_affine4_multi_decode BIT-FOR-BIT!
template<uint N>
static inline void ops_aff4_mb_xh_impl(constant OpsMultiAff4Params &p, uint tgid, uint lane, uint sg) {
    if (tgid >= p.total_tg_x) return;
    uint pidx = 0u;
    uint prev_tg = 0u;
    for (uint k = 0u; k < p.n_projs; ++k) {
        if (tgid < p.tg_end[k]) {
            pidx = k;
            break;
        }
        prev_tg = p.tg_end[k];
    }
    uint p_rows = p.rows[pidx];
    uint cols4 = p.cols >> 2;
    uint ng = p.cols >> 6;
    uint words_per_row = p.cols >> 3;
    uint st = p.stream_idx[pidx];
    device const half4 *xh4 = reinterpret_cast<device const half4 *>(p.xh_addr) + ulong(st) * N * cols4;
    device const float *x_gsum = reinterpret_cast<device const float *>(p.xsum_addr) + ulong(st) * N * ng;
    uint lane_in_g = lane & 7u;
    uint g_in_iter = lane >> 3;
    device float *y_base = reinterpret_cast<device float *>(p.y_addr[pidx]);

    if (N <= 5u) {
        uint r0 = (tgid - prev_tg) * 8u + sg * 2u;
        uint r1 = r0 + 1u;
        if (r0 >= p_rows) return;
        bool v1 = r1 < p_rows;
        device const uint *w0 = reinterpret_cast<device const uint *>(p.w_addr[pidx]) + ulong(r0) * words_per_row;
        device const uint *w1 = v1 ? (reinterpret_cast<device const uint *>(p.w_addr[pidx]) + ulong(r1) * words_per_row) : w0;
        device const ushort *s0 = reinterpret_cast<device const ushort *>(p.s_addr[pidx]) + ulong(r0) * ng;
        device const ushort *s1 = v1 ? (reinterpret_cast<device const ushort *>(p.s_addr[pidx]) + ulong(r1) * ng) : s0;
        device const ushort *b0 = reinterpret_cast<device const ushort *>(p.b_addr[pidx]) + ulong(r0) * ng;
        device const ushort *b1 = v1 ? (reinterpret_cast<device const ushort *>(p.b_addr[pidx]) + ulong(r1) * ng) : b0;

        float a0[N], a1[N];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < N; ++k) { a0[k] = 0.0f; a1[k] = 0.0f; }

        uint col = 0u;
        for (; col + 512u <= p.cols; col += 512u) {
            uint wi0 = (col >> 3) + lane;
            uint wi1 = wi0 + 32u;
            uint gi0 = (col >> 6) + g_in_iter;
            uint gi1 = gi0 + 4u;
            uint pw00 = w0[wi0], pw01 = w0[wi1];
            uint pw10 = v1 ? w1[wi0] : 0u, pw11 = v1 ? w1[wi1] : 0u;
            float sc00 = unpack_bf16_1(s0[gi0]), sc01 = unpack_bf16_1(s0[gi1]);
            float bi00 = (lane_in_g == 0u) ? unpack_bf16_1(b0[gi0]) : 0.0f;
            float bi01 = (lane_in_g == 0u) ? unpack_bf16_1(b0[gi1]) : 0.0f;
            float sc10 = v1 ? unpack_bf16_1(s1[gi0]) : 0.0f;
            float sc11 = v1 ? unpack_bf16_1(s1[gi1]) : 0.0f;
            float bi10 = (v1 && lane_in_g == 0u) ? unpack_bf16_1(b1[gi0]) : 0.0f;
            float bi11 = (v1 && lane_in_g == 0u) ? unpack_bf16_1(b1[gi1]) : 0.0f;
            half4 n0a = half4(pw00 & 15u, (pw00 >> 4) & 15u, (pw00 >> 8) & 15u, (pw00 >> 12) & 15u);
            half4 n0b = half4((pw00 >> 16) & 15u, (pw00 >> 20) & 15u, (pw00 >> 24) & 15u, pw00 >> 28);
            half4 n0c = half4(pw01 & 15u, (pw01 >> 4) & 15u, (pw01 >> 8) & 15u, (pw01 >> 12) & 15u);
            half4 n0d = half4((pw01 >> 16) & 15u, (pw01 >> 20) & 15u, (pw01 >> 24) & 15u, pw01 >> 28);
            half4 n1a = half4(pw10 & 15u, (pw10 >> 4) & 15u, (pw10 >> 8) & 15u, (pw10 >> 12) & 15u);
            half4 n1b = half4((pw10 >> 16) & 15u, (pw10 >> 20) & 15u, (pw10 >> 24) & 15u, pw10 >> 28);
            half4 n1c = half4(pw11 & 15u, (pw11 >> 4) & 15u, (pw11 >> 8) & 15u, (pw11 >> 12) & 15u);
            half4 n1d = half4((pw11 >> 16) & 15u, (pw11 >> 20) & 15u, (pw11 >> 24) & 15u, pw11 >> 28);
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < N; ++k) {
                ulong xb = ulong(k) * cols4;
                half4 xa0 = xh4[xb + wi0 * 2u], xb0 = xh4[xb + wi0 * 2u + 1u];
                half4 xa1 = xh4[xb + wi1 * 2u], xb1 = xh4[xb + wi1 * 2u + 1u];
                float gs0 = (lane_in_g == 0u) ? x_gsum[ulong(k) * ng + gi0] : 0.0f;
                float gs1 = (lane_in_g == 0u) ? x_gsum[ulong(k) * ng + gi1] : 0.0f;
                a0[k] = fma(float(half(dot(n0a, xa0) + dot(n0b, xb0))), sc00, a0[k]);
                if (lane_in_g == 0u) a0[k] = fma(gs0, bi00, a0[k]);
                a0[k] = fma(float(half(dot(n0c, xa1) + dot(n0d, xb1))), sc01, a0[k]);
                if (lane_in_g == 0u) a0[k] = fma(gs1, bi01, a0[k]);
                if (v1) {
                    a1[k] = fma(float(half(dot(n1a, xa0) + dot(n1b, xb0))), sc10, a1[k]);
                    if (lane_in_g == 0u) a1[k] = fma(gs0, bi10, a1[k]);
                    a1[k] = fma(float(half(dot(n1c, xa1) + dot(n1d, xb1))), sc11, a1[k]);
                    if (lane_in_g == 0u) a1[k] = fma(gs1, bi11, a1[k]);
                }
            }
        }
        for (; col < p.cols; col += 256u) {
            uint wi = (col >> 3) + lane;
            if (wi < words_per_row) {
                uint gi = (col >> 6) + g_in_iter;
                uint pw0 = w0[wi], pw1 = v1 ? w1[wi] : 0u;
                float sc0 = unpack_bf16_1(s0[gi]);
                float bi0 = (lane_in_g == 0u) ? unpack_bf16_1(b0[gi]) : 0.0f;
                float sc1 = v1 ? unpack_bf16_1(s1[gi]) : 0.0f;
                float bi1 = (v1 && lane_in_g == 0u) ? unpack_bf16_1(b1[gi]) : 0.0f;
                half4 n0a = half4(pw0 & 15u, (pw0 >> 4) & 15u, (pw0 >> 8) & 15u, (pw0 >> 12) & 15u);
                half4 n0b = half4((pw0 >> 16) & 15u, (pw0 >> 20) & 15u, (pw0 >> 24) & 15u, pw0 >> 28);
                half4 n1a = half4(pw1 & 15u, (pw1 >> 4) & 15u, (pw1 >> 8) & 15u, (pw1 >> 12) & 15u);
                half4 n1b = half4((pw1 >> 16) & 15u, (pw1 >> 20) & 15u, (pw1 >> 24) & 15u, pw1 >> 28);
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < N; ++k) {
                    ulong xb = ulong(k) * cols4;
                    half4 xa = xh4[xb + wi * 2u], xb4 = xh4[xb + wi * 2u + 1u];
                    float gs = (lane_in_g == 0u) ? x_gsum[ulong(k) * ng + gi] : 0.0f;
                    a0[k] = fma(float(half(dot(n0a, xa) + dot(n0b, xb4))), sc0, a0[k]);
                    if (lane_in_g == 0u) a0[k] = fma(gs, bi0, a0[k]);
                    if (v1) {
                        a1[k] = fma(float(half(dot(n1a, xa) + dot(n1b, xb4))), sc1, a1[k]);
                        if (lane_in_g == 0u) a1[k] = fma(gs, bi1, a1[k]);
                    }
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < N; ++k) {
            float t0 = simd_sum(a0[k]);
            if (lane == 0u) y_base[ulong(k) * p_rows + r0] = t0;
            if (v1) {
                float t1 = simd_sum(a1[k]);
                if (lane == 0u) y_base[ulong(k) * p_rows + r1] = t1;
            }
        }
        return;
    }

    uint row = (tgid - prev_tg) * 4u + sg;
    if (row >= p_rows) return;
    device const uint *w0 = reinterpret_cast<device const uint *>(p.w_addr[pidx]) + ulong(row) * words_per_row;
    device const ushort *s0 = reinterpret_cast<device const ushort *>(p.s_addr[pidx]) + ulong(row) * ng;
    device const ushort *b0 = reinterpret_cast<device const ushort *>(p.b_addr[pidx]) + ulong(row) * ng;

    float acc[N];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < N; ++k) acc[k] = 0.0f;

    uint col = 0u;
    for (; col + 512u <= p.cols; col += 512u) {
        uint wi0 = (col >> 3) + lane;
        uint wi1 = wi0 + 32u;
        uint gi0 = (col >> 6) + g_in_iter;
        uint gi1 = gi0 + 4u;
        uint pw0 = w0[wi0], pw1 = w0[wi1];
        float sc0 = unpack_bf16_1(s0[gi0]);
        float sc1 = unpack_bf16_1(s0[gi1]);
        float bi0 = (lane_in_g == 0u) ? unpack_bf16_1(b0[gi0]) : 0.0f;
        float bi1 = (lane_in_g == 0u) ? unpack_bf16_1(b0[gi1]) : 0.0f;
        half4 n0a = half4(pw0 & 15u, (pw0 >> 4) & 15u, (pw0 >> 8) & 15u, (pw0 >> 12) & 15u);
        half4 n0b = half4((pw0 >> 16) & 15u, (pw0 >> 20) & 15u, (pw0 >> 24) & 15u, pw0 >> 28);
        half4 n1a = half4(pw1 & 15u, (pw1 >> 4) & 15u, (pw1 >> 8) & 15u, (pw1 >> 12) & 15u);
        half4 n1b = half4((pw1 >> 16) & 15u, (pw1 >> 20) & 15u, (pw1 >> 24) & 15u, pw1 >> 28);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < N; ++k) {
            ulong xb = ulong(k) * cols4;
            acc[k] = fma(float(half(dot(n0a, xh4[xb + wi0 * 2u]) + dot(n0b, xh4[xb + wi0 * 2u + 1u]))), sc0, acc[k]);
            if (lane_in_g == 0u) acc[k] = fma(x_gsum[ulong(k) * ng + gi0], bi0, acc[k]);
            acc[k] = fma(float(half(dot(n1a, xh4[xb + wi1 * 2u]) + dot(n1b, xh4[xb + wi1 * 2u + 1u]))), sc1, acc[k]);
            if (lane_in_g == 0u) acc[k] = fma(x_gsum[ulong(k) * ng + gi1], bi1, acc[k]);
        }
    }
    for (; col < p.cols; col += 256u) {
        uint wi = (col >> 3) + lane;
        if (wi < words_per_row) {
            uint gi = (col >> 6) + g_in_iter;
            uint pw = w0[wi];
            float sc = unpack_bf16_1(s0[gi]);
            float bi = (lane_in_g == 0u) ? unpack_bf16_1(b0[gi]) : 0.0f;
            half4 na = half4(pw & 15u, (pw >> 4) & 15u, (pw >> 8) & 15u, (pw >> 12) & 15u);
            half4 nb = half4((pw >> 16) & 15u, (pw >> 20) & 15u, (pw >> 24) & 15u, pw >> 28);
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < N; ++k) {
                ulong xb = ulong(k) * cols4;
                acc[k] = fma(float(half(dot(na, xh4[xb + wi * 2u]) + dot(nb, xh4[xb + wi * 2u + 1u]))), sc, acc[k]);
                if (lane_in_g == 0u) acc[k] = fma(x_gsum[ulong(k) * ng + gi], bi, acc[k]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < N; ++k) {
        float tv = simd_sum(acc[k]);
        if (lane == 0u) y_base[ulong(k) * p_rows + row] = tv;
    }
}

kernel void ops_affine4_multi_batch_n2(constant OpsMultiAff4Params &p [[buffer(0)]], uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { ops_aff4_mb_xh_impl<2u>(p, tgid, lane, sg); }
kernel void ops_affine4_multi_batch_n3(constant OpsMultiAff4Params &p [[buffer(0)]], uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { ops_aff4_mb_xh_impl<3u>(p, tgid, lane, sg); }
kernel void ops_affine4_multi_batch_n4(constant OpsMultiAff4Params &p [[buffer(0)]], uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { ops_aff4_mb_xh_impl<4u>(p, tgid, lane, sg); }
kernel void ops_affine4_multi_batch_n5(constant OpsMultiAff4Params &p [[buffer(0)]], uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { ops_aff4_mb_xh_impl<5u>(p, tgid, lane, sg); }
kernel void ops_affine4_multi_batch_n6(constant OpsMultiAff4Params &p [[buffer(0)]], uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { ops_aff4_mb_xh_impl<6u>(p, tgid, lane, sg); }
kernel void ops_affine4_multi_batch_n7(constant OpsMultiAff4Params &p [[buffer(0)]], uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { ops_aff4_mb_xh_impl<7u>(p, tgid, lane, sg); }
kernel void ops_affine4_multi_batch_n8(constant OpsMultiAff4Params &p [[buffer(0)]], uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { ops_aff4_mb_xh_impl<8u>(p, tgid, lane, sg); }

// 1-wave SIMT Affine 4-bit g64 multi-projection for count = 9..16: reads each weight row ONCE across all 9..16 tokens!
// 100% bit-identical to ops_affine4_multi_decode and n2..n8; compile-time unrolled acc[16] -> ZERO stack spills.
kernel void ops_affine4_multi_batch_n16(constant OpsMultiAff4Params &p [[buffer(0)]],
                                        uint tgid [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]]) {
    uint n = p.count;
    if (n == 0u || n > 16u || tgid >= p.total_tg_x) return;
    uint pidx = 0u;
    uint prev_tg = 0u;
    for (uint k = 0u; k < p.n_projs; ++k) {
        if (tgid < p.tg_end[k]) {
            pidx = k;
            break;
        }
        prev_tg = p.tg_end[k];
    }
    uint p_rows = p.rows[pidx];
    uint row = (tgid - prev_tg) * 4u + sg;
    if (row >= p_rows) return;
    uint cols4 = p.cols >> 2;
    uint ng = p.cols >> 6;
    uint words_per_row = p.cols >> 3;
    uint st = p.stream_idx[pidx];
    device const half4 *xh4 = reinterpret_cast<device const half4 *>(p.xh_addr) + ulong(st) * n * cols4;
    device const float *x_gsum = reinterpret_cast<device const float *>(p.xsum_addr) + ulong(st) * n * ng;
    uint lane_in_g = lane & 7u;
    uint g_in_iter = lane >> 3;
    device float *y_base = reinterpret_cast<device float *>(p.y_addr[pidx]);
    device const uint *w0 = reinterpret_cast<device const uint *>(p.w_addr[pidx]) + ulong(row) * words_per_row;
    device const ushort *s0 = reinterpret_cast<device const ushort *>(p.s_addr[pidx]) + ulong(row) * ng;
    device const ushort *b0 = reinterpret_cast<device const ushort *>(p.b_addr[pidx]) + ulong(row) * ng;

    float acc[16];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) acc[k] = 0.0f;

    uint col = 0u;
    for (; col + 512u <= p.cols; col += 512u) {
        uint wi0 = (col >> 3) + lane;
        uint wi1 = wi0 + 32u;
        uint gi0 = (col >> 6) + g_in_iter;
        uint gi1 = gi0 + 4u;
        uint pw0 = w0[wi0], pw1 = w0[wi1];
        float sc0 = unpack_bf16_1(s0[gi0]);
        float sc1 = unpack_bf16_1(s0[gi1]);
        float bi0 = (lane_in_g == 0u) ? unpack_bf16_1(b0[gi0]) : 0.0f;
        float bi1 = (lane_in_g == 0u) ? unpack_bf16_1(b0[gi1]) : 0.0f;
        half4 n0a = half4(pw0 & 15u, (pw0 >> 4) & 15u, (pw0 >> 8) & 15u, (pw0 >> 12) & 15u);
        half4 n0b = half4((pw0 >> 16) & 15u, (pw0 >> 20) & 15u, (pw0 >> 24) & 15u, pw0 >> 28);
        half4 n1a = half4(pw1 & 15u, (pw1 >> 4) & 15u, (pw1 >> 8) & 15u, (pw1 >> 12) & 15u);
        half4 n1b = half4((pw1 >> 16) & 15u, (pw1 >> 20) & 15u, (pw1 >> 24) & 15u, pw1 >> 28);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 16u; ++k) {
            if (k < n) {
                ulong xb = ulong(k) * cols4;
                acc[k] = fma(float(half(dot(n0a, xh4[xb + wi0 * 2u]) + dot(n0b, xh4[xb + wi0 * 2u + 1u]))), sc0, acc[k]);
                if (lane_in_g == 0u) acc[k] = fma(x_gsum[ulong(k) * ng + gi0], bi0, acc[k]);
                acc[k] = fma(float(half(dot(n1a, xh4[xb + wi1 * 2u]) + dot(n1b, xh4[xb + wi1 * 2u + 1u]))), sc1, acc[k]);
                if (lane_in_g == 0u) acc[k] = fma(x_gsum[ulong(k) * ng + gi1], bi1, acc[k]);
            }
        }
    }
    for (; col < p.cols; col += 256u) {
        uint wi = (col >> 3) + lane;
        if (wi < words_per_row) {
            uint gi = (col >> 6) + g_in_iter;
            uint pw = w0[wi];
            float sc = unpack_bf16_1(s0[gi]);
            float bi = (lane_in_g == 0u) ? unpack_bf16_1(b0[gi]) : 0.0f;
            half4 na = half4(pw & 15u, (pw >> 4) & 15u, (pw >> 8) & 15u, (pw >> 12) & 15u);
            half4 nb = half4((pw >> 16) & 15u, (pw >> 20) & 15u, (pw >> 24) & 15u, pw >> 28);
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 16u; ++k) {
                if (k < n) {
                    ulong xb = ulong(k) * cols4;
                    acc[k] = fma(float(half(dot(na, xh4[xb + wi * 2u]) + dot(nb, xh4[xb + wi * 2u + 1u]))), sc, acc[k]);
                    if (lane_in_g == 0u) acc[k] = fma(x_gsum[ulong(k) * ng + gi], bi, acc[k]);
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        if (k < n) {
            float tv = simd_sum(acc[k]);
            if (lane == 0u) y_base[ulong(k) * p_rows + row] = tv;
        }
    }
}

#if __METAL_VERSION__ >= 410 && defined(__HAVE_TENSOR__) && defined(__HAVE_PACKED_NUMERIC__)
// Metal 4.1 Hardware uint4b_format NAX multi-projection Affine 4-bit g64 kernel (count = 1..16):
// BM=16 BN=64 BK=64 NSG=4, 1 KB loop / 4 KB epilogue SRAM (8 TGs/core, 2x occupancy vs BN=128!),
// compile-time unrolled `MAX_M` (1 / 4 / 8 / 16) -> ZERO `bacc` stack spills!
// 100% bit-identical across count = 1..16. Grid: (total_tg_x, 1, 1) with 64 rows/TG, TG = 128 (4 SIMDs).
template<int MAX_M>
static inline void ops_aff4_mb_u4nax_impl(constant OpsMultiAff4Params &p,
                                          threadgroup float (&smem)[16 * 64],
                                          uint tgid, uint tid) {
    uint n = p.count;
    if (n == 0u || n > uint(MAX_M) || tgid >= p.total_tg_x) return;
    uint pidx = 0u;
    uint prev_tg = 0u;
    for (uint k = 0u; k < p.n_projs; ++k) {
        if (tgid < p.tg_end[k]) {
            pidx = k;
            break;
        }
        prev_tg = p.tg_end[k];
    }
    int row0 = int((tgid - prev_tg) * 64u);
    int p_rows = int(p.rows[pidx]);
    if (row0 >= p_rows) return;
    int n_rem = min(64, p_rows - row0);
    int m_len = int(n);
    int K = int(p.cols);
    int G = K >> 6;

    threadgroup float *tg_sc = smem; // first 1 KB [4 * 64] in loop; aliased with 4 KB epilogue [16 * 64]

    uint st = p.stream_idx[pidx];
    device half *xh_base = reinterpret_cast<device half *>(p.xh_addr) + ulong(st) * n * p.cols;
    device const float *xs_base = reinterpret_cast<device const float *>(p.xsum_addr) + ulong(st) * n * uint(G);
    device uchar *w_base = reinterpret_cast<device uchar *>(p.w_addr[pidx]);
    device const ushort *s_base = reinterpret_cast<device const ushort *>(p.s_addr[pidx]);
    device const ushort *b_base = reinterpret_cast<device const ushort *>(p.b_addr[pidx]);

    constexpr int BM = 16, BN = 64, BK = 64, NSG = 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;
    using WPtr = typename tensor<device metal::uint4b_format, dextents<int, 2>, tensor_inline>::data_handle_type;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        xh_base, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tW0 = tensor<device metal::uint4b_format, dextents<int, 2>, tensor_inline>(
        reinterpret_cast<WPtr>(w_base + ulong(row0) * (K >> 1)), dextents<int, 2>(BK, n_rem), array<int, 2>{1, K});
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    auto tmp = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    float bacc[MAX_M];
    #pragma clang loop unroll(full)
    for (int r = 0; r < MAX_M; ++r) bacc[r] = 0.0f;

    int c = int(tid);
    bool g_mod4 = ((G & 3) == 0);
    int G4 = G >> 2;
    device const ushort4 *sc4 = reinterpret_cast<device const ushort4 *>(s_base);
    device const ushort4 *bi4 = reinterpret_cast<device const ushort4 *>(b_base);

    for (int g = 0; g < G; g += 4) {
        int nsub = min(4, G - g);
        if (c < 64) {
            if (g_mod4 && c < n_rem) {
                ushort4 sv = sc4[ulong(row0 + c) * G4 + (g >> 2)];
                ushort4 bv = bi4[ulong(row0 + c) * G4 + (g >> 2)];
                float b0 = unpack_bf16_1(bv.x), b1 = unpack_bf16_1(bv.y);
                float b2 = unpack_bf16_1(bv.z), b3 = unpack_bf16_1(bv.w);
                tg_sc[0 * BN + c] = unpack_bf16_1(sv.x);
                tg_sc[1 * BN + c] = unpack_bf16_1(sv.y);
                tg_sc[2 * BN + c] = unpack_bf16_1(sv.z);
                tg_sc[3 * BN + c] = unpack_bf16_1(sv.w);
                #pragma clang loop unroll(full)
                for (int r = 0; r < MAX_M; ++r) {
                    if (r < m_len) {
                        float4 xs = reinterpret_cast<device const float4 *>(xs_base + ulong(r) * G + g)[0];
                        bacc[r] = fma(xs.w, b3, fma(xs.z, b2, fma(xs.y, b1, fma(xs.x, b0, bacc[r]))));
                    }
                }
            } else if (c < n_rem) {
                for (int sub = 0; sub < 4; ++sub) {
                    if (sub < nsub) {
                        ulong idx = ulong(row0 + c) * G + uint(g + sub);
                        tg_sc[sub * BN + c] = unpack_bf16_1(s_base[idx]);
                        float bv = unpack_bf16_1(b_base[idx]);
                        #pragma clang loop unroll(full)
                        for (int r = 0; r < MAX_M; ++r) {
                            if (r < m_len) bacc[r] = fma(xs_base[ulong(r) * G + uint(g + sub)], bv, bacc[r]);
                        }
                    } else {
                        tg_sc[sub * BN + c] = 0.0f;
                    }
                }
            } else {
                tg_sc[0 * BN + c] = 0.0f; tg_sc[1 * BN + c] = 0.0f;
                tg_sc[2 * BN + c] = 0.0f; tg_sc[3 * BN + c] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int sub = 0; sub < nsub; ++sub) {
            int k_off = (g + sub) << 6;
            auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
                xh_base + ulong(k_off), dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
            auto tW = tensor<device metal::uint4b_format, dextents<int, 2>, tensor_inline>(
                reinterpret_cast<WPtr>(w_base + ulong(row0) * (K >> 1) + ulong(k_off >> 1)),
                dextents<int, 2>(BK, n_rem), array<int, 2>{1, K});
            op.run(tA, tW, tmp);
            threadgroup const float *scg = tg_sc + sub * BN;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    auto coord = acc.get_multidimensional_index(i);
                    acc[i] = fma(tmp[i], scg[coord[0]], acc[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tC = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(smem, extents<int, BN, BM>());
    acc.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *y_base = reinterpret_cast<device float *>(p.y_addr[pidx]);
    if (c < n_rem) {
        uint r_g = uint(row0 + c);
        #pragma clang loop unroll(full)
        for (int r = 0; r < MAX_M; ++r) {
            if (r < m_len) {
                y_base[ulong(r) * uint(p_rows) + r_g] = smem[r * BN + c] + bacc[r];
            }
        }
    }
}

kernel void ops_affine4_multi_batch_nax_m1(constant OpsMultiAff4Params &p [[buffer(0)]], uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float smem[16 * 64];
    ops_aff4_mb_u4nax_impl<1>(p, smem, tgid, tid);
}
kernel void ops_affine4_multi_batch_nax_m4(constant OpsMultiAff4Params &p [[buffer(0)]], uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float smem[16 * 64];
    ops_aff4_mb_u4nax_impl<4>(p, smem, tgid, tid);
}
kernel void ops_affine4_multi_batch_nax_m8(constant OpsMultiAff4Params &p [[buffer(0)]], uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float smem[16 * 64];
    ops_aff4_mb_u4nax_impl<8>(p, smem, tgid, tid);
}
kernel void ops_affine4_multi_batch_nax(constant OpsMultiAff4Params &p [[buffer(0)]], uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float smem[16 * 64];
    ops_aff4_mb_u4nax_impl<16>(p, smem, tgid, tid);
}

// High-BW double-buffered Hybrid TG-Dequant + FP16 NAX multi-projection Affine 4-bit g64 kernel (count = 1..16):
// BM=16, BN=64, BK=64, NSG=4 (128 threads, 16 KB W_tg[2][64*64]), folds scale+bias into W_tg (0 x_sum, 0 bacc!),
// direct vectorized acc.store(tY), flat ~2.0 ms across count = 1..16 and 100% bit-exact across count = 1..16!
inline void ops_load_u4_64x64(uint64_t w_addr, uint64_t s_addr, uint64_t b_addr,
                              threadgroup half *W_tg, uint n0, uint k0, uint N, uint K, uint tid) {
    uint r_base = tid >> 2; // 0..31
    uint chunk = tid & 3u;  // 0..3 (16 elems each = 64 cols)
    uint G = K >> 6;
    uint g = k0 >> 6;
    device const uchar *W = reinterpret_cast<device const uchar *>(w_addr);
    device const ushort *S = reinterpret_cast<device const ushort *>(s_addr);
    device const ushort *B = reinterpret_cast<device const ushort *>(b_addr);
    #pragma clang loop unroll(full)
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint r_loc = r_base + pass * 32u;
        uint rg = min(n0 + r_loc, N - 1u);
        threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_loc * 64u + chunk * 16u);
        half sc = half(unpack_bf16_1(S[ulong(rg) * G + g]));
        half bi = half(unpack_bf16_1(B[ulong(rg) * G + g]));
        device const ushort *wr = reinterpret_cast<device const ushort *>(W + ulong(rg) * (K >> 1));
        ushort4 pk = *reinterpret_cast<device const ushort4 *>(wr + ((k0 + chunk * 16u) >> 2));
        dst4[0] = half4(pk.x & 15u, (pk.x >> 4) & 15u, (pk.x >> 8) & 15u, (pk.x >> 12) & 15u) * sc + bi;
        dst4[1] = half4(pk.y & 15u, (pk.y >> 4) & 15u, (pk.y >> 8) & 15u, (pk.y >> 12) & 15u) * sc + bi;
        dst4[2] = half4(pk.z & 15u, (pk.z >> 4) & 15u, (pk.z >> 8) & 15u, (pk.z >> 12) & 15u) * sc + bi;
        dst4[3] = half4(pk.w & 15u, (pk.w >> 4) & 15u, (pk.w >> 8) & 15u, (pk.w >> 12) & 15u) * sc + bi;
    }
}

kernel void ops_affine4_multi_hyb_16x64(constant OpsMultiAff4Params &p [[buffer(0)]],
                                        uint tgid [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64]; // 16 KB double-buffered!
    uint n = p.count;
    if (n == 0u || n > 16u || tgid >= p.total_tg_x) return;
    uint pidx = 0u;
    uint prev_tg = 0u;
    for (uint k = 0u; k < p.n_projs; ++k) {
        if (tgid < p.tg_end[k]) {
            pidx = k;
            break;
        }
        prev_tg = p.tg_end[k];
    }
    uint p_rows = p.rows[pidx];
    uint n0 = (tgid - prev_tg) * 64u;
    if (n0 >= p_rows) return;
    int n_rem = min(64, int(p_rows) - int(n0));
    int m_len = int(n);
    int K = int(p.cols);
    uint st = p.stream_idx[pidx];
    device half *xh_base = reinterpret_cast<device half *>(p.xh_addr) + ulong(st) * n * p.cols;
    device float *y_base = reinterpret_cast<device float *>(p.y_addr[pidx]);

    constexpr int BM = 16, BN = 64, BK = 64, NSG = 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        xh_base, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[0], extents<int, BK, BN>());
    auto tW1 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[1], extents<int, BK, BN>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    ops_load_u4_64x64(p.w_addr[pidx], p.s_addr[pidx], p.b_addr[pidx], W_tg[0], n0, 0u, p_rows, p.cols, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (uint k0 = 0u; k0 < p.cols; k0 += 64u) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            xh_base + k0, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        if (buf == 0) op.run(tA, tW0, acc);
        else          op.run(tA, tW1, acc);
        uint nk = k0 + 64u;
        if (nk < p.cols) {
            ops_load_u4_64x64(p.w_addr[pidx], p.s_addr[pidx], p.b_addr[pidx], W_tg[buf ^ 1], n0, nk, p_rows, p.cols, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    auto tY = tensor<device float, dextents<int, 2>, tensor_inline>(
        y_base + n0, dextents<int, 2>(n_rem, m_len), array<int, 2>{1, int(p_rows)});
    acc.store(tY);
}

// Ultra-high-occupancy BN=32 Hybrid TG-Dequant + FP16 NAX multi-projection Affine 4-bit g64 (count = 1..16):
// BM=16, BN=32, BK=64, NSG=4 (8 KB W_tg[2][32*64], 1-pass 0-loop loader, 2x TGs for o_proj, 4 acc regs/thread!).
inline void ops_load_u4_32x64(uint64_t w_addr, uint64_t s_addr, uint64_t b_addr,
                              threadgroup half *W_tg, uint n0, uint k0, uint N, uint K, uint tid) {
    uint r_loc = tid >> 2;  // 0..31 (all 32 rows in 1 pass!)
    uint chunk = tid & 3u;  // 0..3 (16 elems each = 64 cols)
    uint rg = min(n0 + r_loc, N - 1u);
    uint G = K >> 6;
    uint g = k0 >> 6;
    device const uchar *W = reinterpret_cast<device const uchar *>(w_addr);
    device const ushort *S = reinterpret_cast<device const ushort *>(s_addr);
    device const ushort *B = reinterpret_cast<device const ushort *>(b_addr);
    threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_loc * 64u + chunk * 16u);
    half sc = half(unpack_bf16_1(S[ulong(rg) * G + g]));
    half bi = half(unpack_bf16_1(B[ulong(rg) * G + g]));
    device const ushort *wr = reinterpret_cast<device const ushort *>(W + ulong(rg) * (K >> 1));
    ushort4 pk = *reinterpret_cast<device const ushort4 *>(wr + ((k0 + chunk * 16u) >> 2));
    dst4[0] = half4(pk.x & 15u, (pk.x >> 4) & 15u, (pk.x >> 8) & 15u, (pk.x >> 12) & 15u) * sc + bi;
    dst4[1] = half4(pk.y & 15u, (pk.y >> 4) & 15u, (pk.y >> 8) & 15u, (pk.y >> 12) & 15u) * sc + bi;
    dst4[2] = half4(pk.z & 15u, (pk.z >> 4) & 15u, (pk.z >> 8) & 15u, (pk.z >> 12) & 15u) * sc + bi;
    dst4[3] = half4(pk.w & 15u, (pk.w >> 4) & 15u, (pk.w >> 8) & 15u, (pk.w >> 12) & 15u) * sc + bi;
}

kernel void ops_affine4_multi_hyb_16x32(constant OpsMultiAff4Params &p [[buffer(0)]],
                                        uint tgid [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][32 * 64]; // 8 KB double-buffered -> 4 TGs/core on M5!
    uint n = p.count;
    if (n == 0u || n > 16u || tgid >= p.total_tg_x) return;
    uint pidx = 0u;
    uint prev_tg = 0u;
    for (uint k = 0u; k < p.n_projs; ++k) {
        if (tgid < p.tg_end[k]) {
            pidx = k;
            break;
        }
        prev_tg = p.tg_end[k];
    }
    uint p_rows = p.rows[pidx];
    uint n0 = (tgid - prev_tg) * 32u;
    if (n0 >= p_rows) return;
    int n_rem = min(32, int(p_rows) - int(n0));
    int m_len = int(n);
    int K = int(p.cols);
    uint st = p.stream_idx[pidx];
    device half *xh_base = reinterpret_cast<device half *>(p.xh_addr) + ulong(st) * n * p.cols;
    device float *y_base = reinterpret_cast<device float *>(p.y_addr[pidx]);

    constexpr int BM = 16, BN = 32, BK = 64, NSG = 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        xh_base, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[0], extents<int, BK, BN>());
    auto tW1 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[1], extents<int, BK, BN>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    ops_load_u4_32x64(p.w_addr[pidx], p.s_addr[pidx], p.b_addr[pidx], W_tg[0], n0, 0u, p_rows, p.cols, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (uint k0 = 0u; k0 < p.cols; k0 += 64u) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            xh_base + k0, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        if (buf == 0) op.run(tA, tW0, acc);
        else          op.run(tA, tW1, acc);
        uint nk = k0 + 64u;
        if (nk < p.cols) {
            ops_load_u4_32x64(p.w_addr[pidx], p.s_addr[pidx], p.b_addr[pidx], W_tg[buf ^ 1], n0, nk, p_rows, p.cols, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    auto tY = tensor<device float, dextents<int, 2>, tensor_inline>(
        y_base + n0, dextents<int, 2>(n_rem, m_len), array<int, 2>{1, int(p_rows)});
    acc.store(tY);
}

// 4 KB SRAM / NSG=2 (64 threads) BN=16 Hybrid TG-Dequant + FP16 NAX for narrow-N projections (e.g. o_proj 2304 rows -> 144 TGs!):
inline void ops_load_u4_16x64(uint64_t w_addr, uint64_t s_addr, uint64_t b_addr,
                              threadgroup half *W_tg, uint n0, uint k0, uint N, uint K, uint tid) {
    uint r_loc = tid >> 2;  // 0..15 (all 16 rows in 1 pass with 64 threads!)
    uint chunk = tid & 3u;  // 0..3 (16 elems each = 64 cols)
    uint rg = min(n0 + r_loc, N - 1u);
    uint G = K >> 6;
    uint g = k0 >> 6;
    device const uchar *W = reinterpret_cast<device const uchar *>(w_addr);
    device const ushort *S = reinterpret_cast<device const ushort *>(s_addr);
    device const ushort *B = reinterpret_cast<device const ushort *>(b_addr);
    threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_loc * 64u + chunk * 16u);
    half sc = half(unpack_bf16_1(S[ulong(rg) * G + g]));
    half bi = half(unpack_bf16_1(B[ulong(rg) * G + g]));
    device const ushort *wr = reinterpret_cast<device const ushort *>(W + ulong(rg) * (K >> 1));
    ushort4 pk = *reinterpret_cast<device const ushort4 *>(wr + ((k0 + chunk * 16u) >> 2));
    dst4[0] = half4(pk.x & 15u, (pk.x >> 4) & 15u, (pk.x >> 8) & 15u, (pk.x >> 12) & 15u) * sc + bi;
    dst4[1] = half4(pk.y & 15u, (pk.y >> 4) & 15u, (pk.y >> 8) & 15u, (pk.y >> 12) & 15u) * sc + bi;
    dst4[2] = half4(pk.z & 15u, (pk.z >> 4) & 15u, (pk.z >> 8) & 15u, (pk.z >> 12) & 15u) * sc + bi;
    dst4[3] = half4(pk.w & 15u, (pk.w >> 4) & 15u, (pk.w >> 8) & 15u, (pk.w >> 12) & 15u) * sc + bi;
}

kernel void ops_affine4_multi_hyb_16x16(constant OpsMultiAff4Params &p [[buffer(0)]],
                                        uint tgid [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][16 * 64]; // 4 KB double-buffered (6+ TGs/core!)
    uint n = p.count;
    if (n == 0u || n > 16u || tgid >= p.total_tg_x) return;
    uint pidx = 0u;
    uint prev_tg = 0u;
    for (uint k = 0u; k < p.n_projs; ++k) {
        if (tgid < p.tg_end[k]) {
            pidx = k;
            break;
        }
        prev_tg = p.tg_end[k];
    }
    uint p_rows = p.rows[pidx];
    uint n0 = (tgid - prev_tg) * 16u;
    if (n0 >= p_rows) return;
    int n_rem = min(16, int(p_rows) - int(n0));
    int m_len = int(n);
    int K = int(p.cols);
    uint st = p.stream_idx[pidx];
    device half *xh_base = reinterpret_cast<device half *>(p.xh_addr) + ulong(st) * n * p.cols;
    device float *y_base = reinterpret_cast<device float *>(p.y_addr[pidx]);

    constexpr int BM = 16, BN = 16, BK = 64, NSG = 2;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        xh_base, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[0], extents<int, BK, BN>());
    auto tW1 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[1], extents<int, BK, BN>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    ops_load_u4_16x64(p.w_addr[pidx], p.s_addr[pidx], p.b_addr[pidx], W_tg[0], n0, 0u, p_rows, p.cols, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (uint k0 = 0u; k0 < p.cols; k0 += 64u) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            xh_base + k0, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        if (buf == 0) op.run(tA, tW0, acc);
        else          op.run(tA, tW1, acc);
        uint nk = k0 + 64u;
        if (nk < p.cols) {
            ops_load_u4_16x64(p.w_addr[pidx], p.s_addr[pidx], p.b_addr[pidx], W_tg[buf ^ 1], n0, nk, p_rows, p.cols, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    auto tY = tensor<device float, dextents<int, 2>, tensor_inline>(
        y_base + n0, dextents<int, 2>(n_rem, m_len), array<int, 2>{1, int(p_rows)});
    acc.store(tY);
}
#endif

// High-BW fused multi-projection decode (v3) for up to 8 Affine 4-bit g64 matrices with per-proj inputs:
// Exact `ops_affine4_greedy_head` 440+ GB/s recipe: stages `x` ONCE into threadgroup half4 SRAM
// (with optional on-the-fly RMSNorm via gamma + norm_sq!) amortized across 32 rows/TG (4 SIMDs x 4 pairs of 2 rows),
// 2x-rate half4 dots + 2x unrolled 512-col coalesced bursts + optional fused static k=4 short_conv + resid + copy!
kernel void ops_affine4_multi_decode(constant OpsMultiAff4Params &p [[buffer(0)]],
                                     uint2 tgid [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half x_tg[4096];
    threadgroup float x_gsum[64];
    threadgroup float sm_sq[4];
    uint t = tgid.y;
    if (t >= p.count || tgid.x >= p.total_tg_x || p.cols > 4096u) return;

    uint pidx = 0u;
    uint prev_tg = 0u;
    for (uint k = 0u; k < p.n_projs; ++k) {
        if (tgid.x < p.tg_end[k]) {
            pidx = k;
            break;
        }
        prev_tg = p.tg_end[k];
    }
    uint base_row = (tgid.x - prev_tg) * 16u;
    uint p_rows = p.rows[pidx];
    if (base_row >= p_rows) return;

    bool do_norm = (p.gamma_addr[pidx] != 0ul);
    uint cols4 = p.cols >> 2;
    uint ng = p.cols >> 6;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(p.x_addr[pidx]) + ulong(t) * cols4;
    device const float4 *g4 = do_norm ? reinterpret_cast<device const float4 *>(p.gamma_addr[pidx]) : x4;
    threadgroup half4 *xh4 = reinterpret_cast<threadgroup half4 *>(x_tg);

    // Deterministic single-pass inv_rms (0 atomics!) matching ops_affine4_multi_batch bit-for-bit.
    uint sub_sg = lane >> 4;
    uint sub_lane = lane & 15u;
    float inv_rms = 1.0f;
    if (do_norm) {
        float sq = 0.0f;
        for (uint g = sg * 2u + sub_sg; g < ng; g += 8u) {
            float4 v = x4[g * 16u + sub_lane];
            sq += dot(v, v);
        }
        sq = simd_sum(sq);
        if (lane == 0u) sm_sq[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 4u ? sm_sq[lane] : 0.0f);
            if (lane == 0u) sm_sq[0] = rsqrt(tot / float(p.cols) + p.norm_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_rms = sm_sq[0];
    }

    // Single-pass load of x4 (+ optional RMSNorm) into half4 SRAM AND exact group sums x_gsum!
    // 4 SIMDs x 2 half-SIMDs (16 lanes = 64 floats = 1 group) -> 8 groups (512 cols) per iteration.
    for (uint g = sg * 2u + sub_sg; g < ng; g += 8u) {
        uint j = g * 16u + sub_lane;
        float4 v = x4[j];
        if (do_norm) v *= g4[j] * inv_rms;
        xh4[j] = half4(v);
        float gs = (v.x + v.y) + (v.z + v.w);
        gs += simd_shuffle_xor(gs, 8u);
        gs += simd_shuffle_xor(gs, 4u);
        gs += simd_shuffle_xor(gs, 2u);
        gs += simd_shuffle_xor(gs, 1u);
        if (sub_lane == 0u) x_gsum[g] = gs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint words_per_row = p.cols >> 3;
    device const uint *w_base = reinterpret_cast<device const uint *>(p.w_addr[pidx]);
    device const ushort *s_base = reinterpret_cast<device const ushort *>(p.s_addr[pidx]);
    device const ushort *b_base = reinterpret_cast<device const ushort *>(p.b_addr[pidx]);
    device float *y_dst = reinterpret_cast<device float *>(p.y_addr[pidx]) + ulong(t) * p_rows;
    uint lane_in_g = lane & 7u;
    uint g_in_iter = lane >> 3;

    for (uint pair = 0u; pair < 2u; ++pair) {
        uint r0 = base_row + pair * 8u + sg * 2u;
        uint r1 = r0 + 1u;
        if (r0 >= p_rows) break;
        bool v1 = r1 < p_rows;
        device const uint *w0 = w_base + ulong(r0) * words_per_row;
        device const uint *w1 = v1 ? (w_base + ulong(r1) * words_per_row) : w0;
        device const ushort *s0 = s_base + ulong(r0) * ng;
        device const ushort *s1 = v1 ? (s_base + ulong(r1) * ng) : s0;
        device const ushort *b0 = b_base + ulong(r0) * ng;
        device const ushort *b1 = v1 ? (b_base + ulong(r1) * ng) : b0;

        float a0 = 0.0f, a1 = 0.0f;
        uint col = 0u;
        for (; col + 512u <= p.cols; col += 512u) {
            uint wi0 = (col >> 3) + lane;
            uint wi1 = wi0 + 32u;
            uint gi0 = (col >> 6) + g_in_iter;
            uint gi1 = gi0 + 4u;
            uint pw00 = w0[wi0], pw01 = w0[wi1];
            uint pw10 = v1 ? w1[wi0] : 0u;
            uint pw11 = v1 ? w1[wi1] : 0u;
            half4 xa0 = xh4[wi0 * 2u], xb0 = xh4[wi0 * 2u + 1u];
            half4 xa1 = xh4[wi1 * 2u], xb1 = xh4[wi1 * 2u + 1u];

            half4 n0a = half4(pw00 & 15u, (pw00 >> 4) & 15u, (pw00 >> 8) & 15u, (pw00 >> 12) & 15u);
            half4 n0b = half4((pw00 >> 16) & 15u, (pw00 >> 20) & 15u, (pw00 >> 24) & 15u, pw00 >> 28);
            a0 = fma(float(dot(n0a, xa0) + dot(n0b, xb0)), unpack_bf16_1(s0[gi0]), a0);
            if (lane_in_g == 0u) a0 = fma(x_gsum[gi0], unpack_bf16_1(b0[gi0]), a0);

            half4 n0c = half4(pw01 & 15u, (pw01 >> 4) & 15u, (pw01 >> 8) & 15u, (pw01 >> 12) & 15u);
            half4 n0d = half4((pw01 >> 16) & 15u, (pw01 >> 20) & 15u, (pw01 >> 24) & 15u, pw01 >> 28);
            a0 = fma(float(dot(n0c, xa1) + dot(n0d, xb1)), unpack_bf16_1(s0[gi1]), a0);
            if (lane_in_g == 0u) a0 = fma(x_gsum[gi1], unpack_bf16_1(b0[gi1]), a0);

            if (v1) {
                half4 n1a = half4(pw10 & 15u, (pw10 >> 4) & 15u, (pw10 >> 8) & 15u, (pw10 >> 12) & 15u);
                half4 n1b = half4((pw10 >> 16) & 15u, (pw10 >> 20) & 15u, (pw10 >> 24) & 15u, pw10 >> 28);
                a1 = fma(float(dot(n1a, xa0) + dot(n1b, xb0)), unpack_bf16_1(s1[gi0]), a1);
                if (lane_in_g == 0u) a1 = fma(x_gsum[gi0], unpack_bf16_1(b1[gi0]), a1);

                half4 n1c = half4(pw11 & 15u, (pw11 >> 4) & 15u, (pw11 >> 8) & 15u, (pw11 >> 12) & 15u);
                half4 n1d = half4((pw11 >> 16) & 15u, (pw11 >> 20) & 15u, (pw11 >> 24) & 15u, pw11 >> 28);
                a1 = fma(float(dot(n1c, xa1) + dot(n1d, xb1)), unpack_bf16_1(s1[gi1]), a1);
                if (lane_in_g == 0u) a1 = fma(x_gsum[gi1], unpack_bf16_1(b1[gi1]), a1);
            }
        }
        for (; col < p.cols; col += 256u) {
            uint wi = (col >> 3) + lane;
            if (wi < words_per_row) {
                uint gi = (col >> 6) + g_in_iter;
                half4 xa = xh4[wi * 2u], xb = xh4[wi * 2u + 1u];
                uint pw0 = w0[wi];
                half4 n0a = half4(pw0 & 15u, (pw0 >> 4) & 15u, (pw0 >> 8) & 15u, (pw0 >> 12) & 15u);
                half4 n0b = half4((pw0 >> 16) & 15u, (pw0 >> 20) & 15u, (pw0 >> 24) & 15u, pw0 >> 28);
                a0 = fma(float(dot(n0a, xa) + dot(n0b, xb)), unpack_bf16_1(s0[gi]), a0);
                if (lane_in_g == 0u) a0 = fma(x_gsum[gi], unpack_bf16_1(b0[gi]), a0);
                if (v1) {
                    uint pw1 = w1[wi];
                    half4 n1a = half4(pw1 & 15u, (pw1 >> 4) & 15u, (pw1 >> 8) & 15u, (pw1 >> 12) & 15u);
                    half4 n1b = half4((pw1 >> 16) & 15u, (pw1 >> 20) & 15u, (pw1 >> 24) & 15u, pw1 >> 28);
                    a1 = fma(float(dot(n1a, xa) + dot(n1b, xb)), unpack_bf16_1(s1[gi]), a1);
                    if (lane_in_g == 0u) a1 = fma(x_gsum[gi], unpack_bf16_1(b1[gi]), a1);
                }
            }
        }
        a0 = simd_sum(a0);
        if (v1) a1 = simd_sum(a1);
        if (lane == 0u) {
            if (p.has_conv != 0u && p.count == 1u && pidx == 0u) {
                device const float *cw = reinterpret_cast<device const float *>(p.conv_w_addr);
                device float *st = reinterpret_cast<device float *>(p.conv_state_addr);
                device const float *res = (p.has_resid != 0u || p.has_copy != 0u)
                    ? reinterpret_cast<device const float *>(p.resid_addr) : y_dst;
                device float *cdst = (p.has_copy != 0u)
                    ? reinterpret_cast<device float *>(p.copy_dst_addr) : y_dst;
                float vals[2] = {a0, a1};
                uint n_v = v1 ? 2u : 1u;
                for (uint r = 0u; r < n_v; ++r) {
                    uint c = r0 + r;
                    float xt = vals[r];
                    float s0v = st[0u * p_rows + c];
                    float s1v = st[1u * p_rows + c];
                    float s2v = st[2u * p_rows + c];
                    float yv = (cw[ulong(c) * 4u + 0u] * s0v + cw[ulong(c) * 4u + 1u] * s1v
                              + cw[ulong(c) * 4u + 2u] * s2v + cw[ulong(c) * 4u + 3u] * xt + xt) * p.conv_inv_scale;
                    if (p.has_resid != 0u) yv += res[c];
                    if (p.has_copy != 0u) cdst[c] = res[c];
                    st[0u * p_rows + c] = s1v;
                    st[1u * p_rows + c] = s2v;
                    st[2u * p_rows + c] = xt;
                    y_dst[c] = yv;
                }
            } else {
                y_dst[r0] = a0;
                if (v1) y_dst[r1] = a1;
            }
        }
    }
}

// Weight-reuse multi-projection small-batch decode (count = 2..=8) for up to 8 Affine 4-bit g64 matrices:
// Reads each Affine 4-bit weight row ONCE across all `count` tokens (up to 8x DRAM reduction!),
// stages 256-col chunks of x[0..count] into 4 KB SRAM, and matches `ops_affine4_multi_decode` bit-for-bit!
// Grid: (total_tg_x, 1, 1) with 8 rows/TG (4 SIMDs x 2 rows/SIMD), TG = 128.
kernel void ops_affine4_multi_batch(constant OpsMultiAff4Params &p [[buffer(0)]],
                                    uint tgid [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half x_tg[8 * 256];
    threadgroup float x_gsum[8 * 4];
    threadgroup float inv_rms_tg[8];
    threadgroup float sm_sq[8][4];
    uint n = p.count;
    if (n == 0u || n > 8u || tgid >= p.total_tg_x || p.cols > 4096u) return;

    uint pidx = 0u;
    uint prev_tg = 0u;
    for (uint k = 0u; k < p.n_projs; ++k) {
        if (tgid < p.tg_end[k]) {
            pidx = k;
            break;
        }
        prev_tg = p.tg_end[k];
    }
    uint base_row = (tgid - prev_tg) * 8u;
    uint p_rows = p.rows[pidx];
    if (base_row >= p_rows) return;

    bool do_norm = (p.gamma_addr[pidx] != 0ul);
    uint cols4 = p.cols >> 2;
    uint ng = p.cols >> 6;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(p.x_addr[pidx]);
    device const float4 *g4 = do_norm ? reinterpret_cast<device const float4 *>(p.gamma_addr[pidx]) : x4;
    threadgroup half4 *xh4 = reinterpret_cast<threadgroup half4 *>(x_tg);
    uint sub_sg = lane >> 4;
    uint sub_lane = lane & 15u;

    if (do_norm) {
        for (uint t = 0u; t < n; ++t) {
            device const float4 *xt4 = x4 + ulong(t) * cols4;
            float sq = 0.0f;
            for (uint g = sg * 2u + sub_sg; g < ng; g += 8u) {
                float4 v = xt4[g * 16u + sub_lane];
                sq += dot(v, v);
            }
            sq = simd_sum(sq);
            if (lane == 0u) sm_sq[t][sg] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            for (uint t = 0u; t < n; ++t) {
                float tot = simd_sum(lane < 4u ? sm_sq[t][lane] : 0.0f);
                if (lane == 0u) inv_rms_tg[t] = rsqrt(tot / float(p.cols) + p.norm_eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint r0 = base_row + sg * 2u;
    uint r1 = r0 + 1u;
    bool v0 = r0 < p_rows;
    bool v1 = r1 < p_rows;
    uint words_per_row = p.cols >> 3;
    device const uint *w_base = reinterpret_cast<device const uint *>(p.w_addr[pidx]);
    device const ushort *s_base = reinterpret_cast<device const ushort *>(p.s_addr[pidx]);
    device const ushort *b_base = reinterpret_cast<device const ushort *>(p.b_addr[pidx]);
    device const uint *w0 = v0 ? (w_base + ulong(r0) * words_per_row) : w_base;
    device const uint *w1 = v1 ? (w_base + ulong(r1) * words_per_row) : w0;
    device const ushort *s0 = v0 ? (s_base + ulong(r0) * ng) : s_base;
    device const ushort *s1 = v1 ? (s_base + ulong(r1) * ng) : s0;
    device const ushort *b0 = v0 ? (b_base + ulong(r0) * ng) : b_base;
    device const ushort *b1 = v1 ? (b_base + ulong(r1) * ng) : b0;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a04 = 0.0f, a05 = 0.0f, a06 = 0.0f, a07 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a14 = 0.0f, a15 = 0.0f, a16 = 0.0f, a17 = 0.0f;
    uint lane_in_g = lane & 7u;
    uint g_in_iter = lane >> 3;

    for (uint col = 0u; col < p.cols; col += 256u) {
        uint g0 = col >> 6;
        uint n_gchunk = min(4u, ng - g0);
        uint total_grps = n * n_gchunk;
        for (uint gi_flat = sg * 2u + sub_sg; gi_flat < total_grps; gi_flat += 8u) {
            uint t = gi_flat / n_gchunk;
            uint gl = gi_flat - t * n_gchunk;
            uint g = g0 + gl;
            uint j = g * 16u + sub_lane;
            float4 v = x4[ulong(t) * cols4 + j];
            if (do_norm) v *= g4[j] * inv_rms_tg[t];
            xh4[t * 64u + gl * 16u + sub_lane] = half4(v);
            float gs = (v.x + v.y) + (v.z + v.w);
            gs += simd_shuffle_xor(gs, 8u);
            gs += simd_shuffle_xor(gs, 4u);
            gs += simd_shuffle_xor(gs, 2u);
            gs += simd_shuffle_xor(gs, 1u);
            if (sub_lane == 0u) x_gsum[t * 4u + gl] = gs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint wi = (col >> 3) + lane;
        if (v0 && wi < words_per_row) {
            uint gi = g0 + g_in_iter;
            uint pw0 = w0[wi];
            float sc0 = unpack_bf16_1(s0[gi]);
            float bi0 = (lane_in_g == 0u) ? unpack_bf16_1(b0[gi]) : 0.0f;
            half4 n0a = half4(pw0 & 15u, (pw0 >> 4) & 15u, (pw0 >> 8) & 15u, (pw0 >> 12) & 15u);
            half4 n0b = half4((pw0 >> 16) & 15u, (pw0 >> 20) & 15u, (pw0 >> 24) & 15u, pw0 >> 28);
            uint lx = lane * 2u;
            #define MB_ACC0(K) do { \
                half4 xa = xh4[(K) * 64u + lx], xb = xh4[(K) * 64u + lx + 1u]; \
                a0##K = fma(float(dot(n0a, xa) + dot(n0b, xb)), sc0, a0##K); \
                if (lane_in_g == 0u) a0##K = fma(x_gsum[(K) * 4u + g_in_iter], bi0, a0##K); \
            } while (0)
            MB_ACC0(0);
            if (n > 1u) { MB_ACC0(1); }
            if (n > 2u) { MB_ACC0(2); }
            if (n > 3u) { MB_ACC0(3); }
            if (n > 4u) { MB_ACC0(4); }
            if (n > 5u) { MB_ACC0(5); }
            if (n > 6u) { MB_ACC0(6); }
            if (n > 7u) { MB_ACC0(7); }
            #undef MB_ACC0

            if (v1) {
                uint pw1 = w1[wi];
                float sc1 = unpack_bf16_1(s1[gi]);
                float bi1 = (lane_in_g == 0u) ? unpack_bf16_1(b1[gi]) : 0.0f;
                half4 n1a = half4(pw1 & 15u, (pw1 >> 4) & 15u, (pw1 >> 8) & 15u, (pw1 >> 12) & 15u);
                half4 n1b = half4((pw1 >> 16) & 15u, (pw1 >> 20) & 15u, (pw1 >> 24) & 15u, pw1 >> 28);
                #define MB_ACC1(K) do { \
                    half4 xa = xh4[(K) * 64u + lx], xb = xh4[(K) * 64u + lx + 1u]; \
                    a1##K = fma(float(dot(n1a, xa) + dot(n1b, xb)), sc1, a1##K); \
                    if (lane_in_g == 0u) a1##K = fma(x_gsum[(K) * 4u + g_in_iter], bi1, a1##K); \
                } while (0)
                MB_ACC1(0);
                if (n > 1u) { MB_ACC1(1); }
                if (n > 2u) { MB_ACC1(2); }
                if (n > 3u) { MB_ACC1(3); }
                if (n > 4u) { MB_ACC1(4); }
                if (n > 5u) { MB_ACC1(5); }
                if (n > 6u) { MB_ACC1(6); }
                if (n > 7u) { MB_ACC1(7); }
                #undef MB_ACC1
            }
        }
        if (col + 256u < p.cols) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!v0) return;
    device float *y_base = reinterpret_cast<device float *>(p.y_addr[pidx]);
    #define MB_STORE(K) do { \
        float t0 = simd_sum(a0##K); \
        if (lane == 0u) y_base[ulong(K) * p_rows + r0] = t0; \
        if (v1) { float t1 = simd_sum(a1##K); if (lane == 0u) y_base[ulong(K) * p_rows + r1] = t1; } \
    } while (0)
    MB_STORE(0);
    if (n > 1u) { MB_STORE(1); }
    if (n > 2u) { MB_STORE(2); }
    if (n > 3u) { MB_STORE(3); }
    if (n > 4u) { MB_STORE(4); }
    if (n > 5u) { MB_STORE(5); }
    if (n > 6u) { MB_STORE(6); }
    if (n > 7u) { MB_STORE(7); }
    #undef MB_STORE
}

struct OpsAff4GreedyParams {
    uint vocab;
    uint unpadded_vocab;
    uint cols;
    float softcap;
    float scale;
};

// Fused Affine 4-bit g64 LM Head + optional logit softcap + tile argmax (0 logit buffer writeback!).
// 8 SIMDs (256 threads) per TG handle 512 vocab rows (64 rows/SIMD in pairs of 2),
// reading `x` ONCE into half SRAM across all 512 rows -> saturates DRAM at 500+ GB/s!
kernel void ops_affine4_greedy_head(device const float *x [[buffer(0)]],
                                    device const uint *w_base [[buffer(1)]],
                                    device const ushort *s_base [[buffer(2)]],
                                    device const ushort *b_base [[buffer(3)]],
                                    device uint *win_ids [[buffer(4)]],
                                    device float *win_vals [[buffer(5)]],
                                    constant OpsAff4GreedyParams &p [[buffer(6)]],
                                    uint tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half x_tg[4096];
    threadgroup float x_gsum[64];
    threadgroup float sm_v[8];
    threadgroup uint sm_i[8];
    if (p.cols > 4096u) return;

    uint cols4 = p.cols >> 2;
    uint ng = p.cols >> 6;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    threadgroup half4 *xh4 = reinterpret_cast<threadgroup half4 *>(x_tg);
    for (uint j = tid; j < cols4; j += 256u) {
        xh4[j] = half4(x4[j]);
    }
    for (uint g = sg; g < ng; g += 8u) {
        float gs = 0.0f;
        if (lane < 16u) {
            float4 v = x4[g * 16u + lane];
            gs = (v.x + v.y) + (v.z + v.w);
        }
        gs = simd_sum(gs);
        if (lane == 0u) x_gsum[g] = gs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint words_per_row = p.cols >> 3;
    uint lane_in_g = lane & 7u;
    uint g_in_iter = lane >> 3;
    uint tile_start = tgid * 512u;
    float best_v = -1e30f;
    uint best_i = 0xFFFFFFFFu;

    for (uint pair = 0u; pair < 32u; ++pair) {
        uint r0 = tile_start + pair * 16u + sg * 2u;
        uint r1 = r0 + 1u;
        if (r0 >= p.unpadded_vocab) break;
        bool v1 = r1 < p.unpadded_vocab;
        device const uint *w0 = w_base + ulong(r0) * words_per_row;
        device const uint *w1 = v1 ? (w_base + ulong(r1) * words_per_row) : w0;
        device const ushort *s0 = s_base + ulong(r0) * ng;
        device const ushort *s1 = v1 ? (s_base + ulong(r1) * ng) : s0;
        device const ushort *b0 = b_base + ulong(r0) * ng;
        device const ushort *b1 = v1 ? (b_base + ulong(r1) * ng) : b0;

        float a0 = 0.0f, a1 = 0.0f;
        uint col = 0u;
        for (; col + 512u <= p.cols; col += 512u) {
            uint wi0 = (col >> 3) + lane;
            uint wi1 = wi0 + 32u;
            uint gi0 = (col >> 6) + g_in_iter;
            uint gi1 = gi0 + 4u;
            uint pw00 = w0[wi0], pw01 = w0[wi1];
            uint pw10 = v1 ? w1[wi0] : 0u;
            uint pw11 = v1 ? w1[wi1] : 0u;
            half4 xa0 = xh4[wi0 * 2u], xb0 = xh4[wi0 * 2u + 1u];
            half4 xa1 = xh4[wi1 * 2u], xb1 = xh4[wi1 * 2u + 1u];

            half4 n0a = half4(pw00 & 15u, (pw00 >> 4) & 15u, (pw00 >> 8) & 15u, (pw00 >> 12) & 15u);
            half4 n0b = half4((pw00 >> 16) & 15u, (pw00 >> 20) & 15u, (pw00 >> 24) & 15u, pw00 >> 28);
            a0 = fma(float(dot(n0a, xa0) + dot(n0b, xb0)), unpack_bf16_1(s0[gi0]), a0);
            if (lane_in_g == 0u) a0 = fma(x_gsum[gi0], unpack_bf16_1(b0[gi0]), a0);

            half4 n0c = half4(pw01 & 15u, (pw01 >> 4) & 15u, (pw01 >> 8) & 15u, (pw01 >> 12) & 15u);
            half4 n0d = half4((pw01 >> 16) & 15u, (pw01 >> 20) & 15u, (pw01 >> 24) & 15u, pw01 >> 28);
            a0 = fma(float(dot(n0c, xa1) + dot(n0d, xb1)), unpack_bf16_1(s0[gi1]), a0);
            if (lane_in_g == 0u) a0 = fma(x_gsum[gi1], unpack_bf16_1(b0[gi1]), a0);

            if (v1) {
                half4 n1a = half4(pw10 & 15u, (pw10 >> 4) & 15u, (pw10 >> 8) & 15u, (pw10 >> 12) & 15u);
                half4 n1b = half4((pw10 >> 16) & 15u, (pw10 >> 20) & 15u, (pw10 >> 24) & 15u, pw10 >> 28);
                a1 = fma(float(dot(n1a, xa0) + dot(n1b, xb0)), unpack_bf16_1(s1[gi0]), a1);
                if (lane_in_g == 0u) a1 = fma(x_gsum[gi0], unpack_bf16_1(b1[gi0]), a1);

                half4 n1c = half4(pw11 & 15u, (pw11 >> 4) & 15u, (pw11 >> 8) & 15u, (pw11 >> 12) & 15u);
                half4 n1d = half4((pw11 >> 16) & 15u, (pw11 >> 20) & 15u, (pw11 >> 24) & 15u, pw11 >> 28);
                a1 = fma(float(dot(n1c, xa1) + dot(n1d, xb1)), unpack_bf16_1(s1[gi1]), a1);
                if (lane_in_g == 0u) a1 = fma(x_gsum[gi1], unpack_bf16_1(b1[gi1]), a1);
            }
        }
        for (; col < p.cols; col += 256u) {
            uint wi = (col >> 3) + lane;
            if (wi < words_per_row) {
                uint gi = (col >> 6) + g_in_iter;
                half4 xa = xh4[wi * 2u];
                half4 xb = xh4[wi * 2u + 1u];

                uint pw0 = w0[wi];
                half4 n0a = half4(pw0 & 15u, (pw0 >> 4) & 15u, (pw0 >> 8) & 15u, (pw0 >> 12) & 15u);
                half4 n0b = half4((pw0 >> 16) & 15u, (pw0 >> 20) & 15u, (pw0 >> 24) & 15u, pw0 >> 28);
                a0 = fma(float(dot(n0a, xa) + dot(n0b, xb)), unpack_bf16_1(s0[gi]), a0);
                if (lane_in_g == 0u) a0 = fma(x_gsum[gi], unpack_bf16_1(b0[gi]), a0);

                if (v1) {
                    uint pw1 = w1[wi];
                    half4 n1a = half4(pw1 & 15u, (pw1 >> 4) & 15u, (pw1 >> 8) & 15u, (pw1 >> 12) & 15u);
                    half4 n1b = half4((pw1 >> 16) & 15u, (pw1 >> 20) & 15u, (pw1 >> 24) & 15u, pw1 >> 28);
                    a1 = fma(float(dot(n1a, xa) + dot(n1b, xb)), unpack_bf16_1(s1[gi]), a1);
                    if (lane_in_g == 0u) a1 = fma(x_gsum[gi], unpack_bf16_1(b1[gi]), a1);
                }
            }
        }
        a0 = simd_sum(a0);
        if (v1) a1 = simd_sum(a1);
        if (lane == 0u) {
            if (p.scale > 0.0f && p.scale != 1.0f) {
                a0 *= p.scale;
                if (v1) a1 *= p.scale;
            }
            if (p.softcap > 0.0f) {
                a0 = ops_tanh(a0 / p.softcap) * p.softcap;
                if (v1) a1 = ops_tanh(a1 / p.softcap) * p.softcap;
            }
            if (a0 > best_v || (a0 == best_v && r0 < best_i)) { best_v = a0; best_i = r0; }
            if (v1 && (a1 > best_v || (a1 == best_v && r1 < best_i))) { best_v = a1; best_i = r1; }
        }
    }
    if (lane == 0u) {
        sm_v[sg] = best_v;
        sm_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sm_v[lane] : -1e30f;
        uint id = (lane < 8u) ? sm_i[lane] : 0xFFFFFFFFu;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            uint oi = simd_shuffle_down(id, off);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (lane == 0u) {
            win_vals[tgid] = v;
            win_ids[tgid] = id;
        }
    }
}

// Fast decode dense BF16 matvec for small K (cols <= 128, cols % 4 == 0, count <= 4):
// 4 SIMDs (128 threads) = 8 rows/TG (2 rows/SIMD, 16 contiguous lanes/row = 128-byte coalesced reads!),
// sharing cached input vector x in threadgroup memory -> 100% DRAM coalescing + full GPU occupancy.
kernel void ops_dense_bf16_smallk(device const float *x [[buffer(0)]],
                                  device const ushort *w [[buffer(1)]],
                                  device float *y [[buffer(2)]],
                                  constant OpsDenseParams &p [[buffer(3)]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float xs[128];
    uint t = tgid.y;
    if (t >= p.count) return;
    if (tid < p.cols) xs[tid] = x[ulong(t) * p.cols + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sub_sg = lane >> 4;
    uint sub_lane = lane & 15u;
    uint row = tgid.x * 8u + sg * 2u + sub_sg;
    float acc = 0.0f;
    if (row < p.rows) {
        device const ushort4 *w4 = reinterpret_cast<device const ushort4 *>(w + ulong(row) * p.cols);
        uint n4 = p.cols >> 2;
        for (uint j = sub_lane; j < n4; j += 16u) {
            ushort4 bw = w4[j];
            float4 fw = float4(unpack_bf16_1(bw.x), unpack_bf16_1(bw.y),
                               unpack_bf16_1(bw.z), unpack_bf16_1(bw.w));
            uint o = j * 4u;
            acc += dot(fw, float4(xs[o], xs[o + 1u], xs[o + 2u], xs[o + 3u]));
        }
    }
    acc += simd_shuffle_xor(acc, 8u);
    acc += simd_shuffle_xor(acc, 4u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 1u);
    if (sub_lane == 0u && row < p.rows) {
        y[ulong(t) * p.rows + row] = acc;
    }
}

// Tiled prefill dense BF16 GEMM: 4 rows x up to 8 tokens per TG (pure register scalars, zero stack spill!).
kernel void ops_dense_bf16_gemm_tiled(device const float *x [[buffer(0)]],
                                      device const ushort *w [[buffer(1)]],
                                      device float *y [[buffer(2)]],
                                      constant OpsDenseParams &p [[buffer(3)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    uint row = tgid.x * 4u + sg;
    uint t0 = tgid.y * 8u;
    if (row >= p.rows || t0 >= p.count) return;
    uint nt = min(8u, p.count - t0);
    uint n4 = p.cols >> 2;
    device const ushort4 *w4 = reinterpret_cast<device const ushort4 *>(w + ulong(row) * p.cols);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    ulong b0 = ulong(t0 + 0u) * n4;
    ulong b1 = ulong(t0 + 1u) * n4;
    ulong b2 = ulong(t0 + 2u) * n4;
    ulong b3 = ulong(t0 + 3u) * n4;
    ulong b4 = ulong(t0 + 4u) * n4;
    ulong b5 = ulong(t0 + 5u) * n4;
    ulong b6 = ulong(t0 + 6u) * n4;
    ulong b7 = ulong(t0 + 7u) * n4;
    for (uint j = lane; j < n4; j += 32u) {
        ushort4 bw = w4[j];
        float4 fw = float4(unpack_bf16_1(bw.x), unpack_bf16_1(bw.y),
                           unpack_bf16_1(bw.z), unpack_bf16_1(bw.w));
        a0 += dot(fw, x4[b0 + j]);
        if (nt > 1u) a1 += dot(fw, x4[b1 + j]);
        if (nt > 2u) a2 += dot(fw, x4[b2 + j]);
        if (nt > 3u) a3 += dot(fw, x4[b3 + j]);
        if (nt > 4u) a4 += dot(fw, x4[b4 + j]);
        if (nt > 5u) a5 += dot(fw, x4[b5 + j]);
        if (nt > 6u) a6 += dot(fw, x4[b6 + j]);
        if (nt > 7u) a7 += dot(fw, x4[b7 + j]);
    }
    a0 = simd_sum(a0); if (lane == 0u) y[ulong(t0 + 0u) * p.rows + row] = a0;
    if (nt > 1u) { a1 = simd_sum(a1); if (lane == 0u) y[ulong(t0 + 1u) * p.rows + row] = a1; }
    if (nt > 2u) { a2 = simd_sum(a2); if (lane == 0u) y[ulong(t0 + 2u) * p.rows + row] = a2; }
    if (nt > 3u) { a3 = simd_sum(a3); if (lane == 0u) y[ulong(t0 + 3u) * p.rows + row] = a3; }
    if (nt > 4u) { a4 = simd_sum(a4); if (lane == 0u) y[ulong(t0 + 4u) * p.rows + row] = a4; }
    if (nt > 5u) { a5 = simd_sum(a5); if (lane == 0u) y[ulong(t0 + 5u) * p.rows + row] = a5; }
    if (nt > 6u) { a6 = simd_sum(a6); if (lane == 0u) y[ulong(t0 + 6u) * p.rows + row] = a6; }
    if (nt > 7u) { a7 = simd_sum(a7); if (lane == 0u) y[ulong(t0 + 7u) * p.rows + row] = a7; }
}

// Fused MessageController forget+gain BF16 projection + tanh gate blend:
// out[t, d] = (1 - tanh(dot(fw[d], hid[t]))) * x[t, d] + tanh(dot(gw[d], hid[t])) * msg[t, d].
// 4 SIMDs (128 threads) = 8 rows/TG (16 contiguous lanes/row = 128-byte coalesced cache lines!).
kernel void ops_message_gate_proj_apply(device const float *x [[buffer(0)]],
                                        device const float *msg [[buffer(1)]],
                                        device const float *hid [[buffer(2)]],
                                        device const ushort *forget_w [[buffer(3)]],
                                        device const ushort *gain_w [[buffer(4)]],
                                        device float *out [[buffer(5)]],
                                        constant OpsDenseParams &p [[buffer(6)]],
                                        uint2 tgid [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float zs[128];
    uint t = tgid.y;
    if (t >= p.count) return;
    if (tid < p.cols) zs[tid] = hid[ulong(t) * p.cols + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sub_sg = lane >> 4;
    uint sub_lane = lane & 15u;
    uint row = tgid.x * 8u + sg * 2u + sub_sg;
    float f = 0.0f, g = 0.0f;
    if (row < p.rows) {
        device const ushort4 *fw4 = reinterpret_cast<device const ushort4 *>(forget_w + ulong(row) * p.cols);
        device const ushort4 *gw4 = reinterpret_cast<device const ushort4 *>(gain_w + ulong(row) * p.cols);
        uint n4 = p.cols >> 2;
        for (uint j = sub_lane; j < n4; j += 16u) {
            uint o = j * 4u;
            float4 zv = float4(zs[o], zs[o + 1u], zs[o + 2u], zs[o + 3u]);
            ushort4 fb = fw4[j];
            ushort4 gb = gw4[j];
            f += dot(float4(unpack_bf16_1(fb.x), unpack_bf16_1(fb.y), unpack_bf16_1(fb.z), unpack_bf16_1(fb.w)), zv);
            g += dot(float4(unpack_bf16_1(gb.x), unpack_bf16_1(gb.y), unpack_bf16_1(gb.z), unpack_bf16_1(gb.w)), zv);
        }
    }
    f += simd_shuffle_xor(f, 8u); f += simd_shuffle_xor(f, 4u);
    f += simd_shuffle_xor(f, 2u); f += simd_shuffle_xor(f, 1u);
    g += simd_shuffle_xor(g, 8u); g += simd_shuffle_xor(g, 4u);
    g += simd_shuffle_xor(g, 2u); g += simd_shuffle_xor(g, 1u);
    if (sub_lane == 0u && row < p.rows) {
        ulong idx = ulong(t) * p.rows + row;
        out[idx] = (1.0f - ops_tanh(f)) * x[idx] + ops_tanh(g) * msg[idx];
    }
}

struct OpsMsgCtrlDownParams {
    uint n_ctrls;
    uint hidden;
    uint rank;
    float eps;
    uint count;
    uint pad0;
    uint64_t x_addr[3];
    uint64_t msg_addr[3];
    uint64_t down_w_addr[3];
    uint64_t hid_addr[3];
    uint64_t norm_sq_addr[3];
};

// Batched single-pass MessagePairNorm + BF16 down_proj for 1..3 controllers (count = 1..8):
// Uses dot-product linearity: dot(w, [x*inv_x, msg*inv_m]) = inv_x*dot(wx, x) + inv_m*dot(wm, msg).
// For count == 1: 2 rows/TG; for count = 2..=8: 1 row/TG reading BF16 down_w ONCE across all tokens!
kernel void ops_msg_ctrl_down_batch(constant OpsMsgCtrlDownParams &p [[buffer(0)]],
                                    uint3 tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
    uint c = tgid.y;
    uint t0 = tgid.z * 8u;
    if (c >= p.n_ctrls || t0 >= p.count) return;
    uint n = min(8u, p.count - t0);
    uint h = p.hidden;
    uint h4 = h >> 2;
    uint cols = h * 2u;
    device const ushort *wb = reinterpret_cast<device const ushort *>(p.down_w_addr[c]);

    if (p.count == 1u) {
        threadgroup float sm[6][4];
        uint r0 = tgid.x * 2u;
        if (r0 >= p.rank) return;
        bool v1 = (r0 + 1u) < p.rank;
        device const float4 *x4 = reinterpret_cast<device const float4 *>(p.x_addr[c]);
        device const float4 *m4 = reinterpret_cast<device const float4 *>(p.msg_addr[c]);
        device const ushort4 *wx0 = reinterpret_cast<device const ushort4 *>(wb + ulong(r0) * cols);
        device const ushort4 *wm0 = wx0 + h4;
        device const ushort4 *wx1 = v1 ? reinterpret_cast<device const ushort4 *>(wb + ulong(r0 + 1u) * cols) : wx0;
        device const ushort4 *wm1 = wx1 + h4;

        float sq_x = 0.0f, sq_m = 0.0f;
        float ax0 = 0.0f, am0 = 0.0f, ax1 = 0.0f, am1 = 0.0f;
        for (uint j = tid; j < h4; j += 128u) {
            float4 vx = x4[j];
            float4 vm = m4[j];
            sq_x += dot(vx, vx);
            sq_m += dot(vm, vm);
            ax0 += dot(float4(as_type<bfloat4>(wx0[j])), vx);
            am0 += dot(float4(as_type<bfloat4>(wm0[j])), vm);
            if (v1) {
                ax1 += dot(float4(as_type<bfloat4>(wx1[j])), vx);
                am1 += dot(float4(as_type<bfloat4>(wm1[j])), vm);
            }
        }
        sq_x = simd_sum(sq_x); sq_m = simd_sum(sq_m);
        ax0 = simd_sum(ax0);   am0 = simd_sum(am0);
        ax1 = simd_sum(ax1);   am1 = simd_sum(am1);
        if (lane == 0u) {
            sm[0][sg] = sq_x; sm[1][sg] = sq_m;
            sm[2][sg] = ax0;  sm[3][sg] = am0;
            sm[4][sg] = ax1;  sm[5][sg] = am1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float t_sq_x = simd_sum(lane < 4u ? sm[0][lane] : 0.0f);
            float t_sq_m = simd_sum(lane < 4u ? sm[1][lane] : 0.0f);
            float t_ax0  = simd_sum(lane < 4u ? sm[2][lane] : 0.0f);
            float t_am0  = simd_sum(lane < 4u ? sm[3][lane] : 0.0f);
            float t_ax1  = v1 ? simd_sum(lane < 4u ? sm[4][lane] : 0.0f) : 0.0f;
            float t_am1  = v1 ? simd_sum(lane < 4u ? sm[5][lane] : 0.0f) : 0.0f;
            if (lane == 0u) {
                float inv_x = rsqrt(t_sq_x / float(h) + p.eps);
                float inv_m = rsqrt(t_sq_m / float(h) + p.eps);
                device float *hd = reinterpret_cast<device float *>(p.hid_addr[c]);
                hd[r0] = t_ax0 * inv_x + t_am0 * inv_m;
                if (v1) hd[r0 + 1u] = t_ax1 * inv_x + t_am1 * inv_m;
            }
        }
        return;
    }

    threadgroup float sm_sqx[8][4];
    threadgroup float sm_sqm[8][4];
    threadgroup float sm_ax[8][4];
    threadgroup float sm_am[8][4];
    uint r = tgid.x;
    if (r >= p.rank) return;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(p.x_addr[c]) + ulong(t0) * h4;
    device const float4 *m4 = reinterpret_cast<device const float4 *>(p.msg_addr[c]) + ulong(t0) * h4;
    device const ushort4 *wx = reinterpret_cast<device const ushort4 *>(wb + ulong(r) * cols);
    device const ushort4 *wm = wx + h4;

    {
        float sx0 = 0.0f, sx1 = 0.0f, sx2 = 0.0f, sx3 = 0.0f, sx4 = 0.0f, sx5 = 0.0f, sx6 = 0.0f, sx7 = 0.0f;
        float ax0 = 0.0f, ax1 = 0.0f, ax2 = 0.0f, ax3 = 0.0f, ax4 = 0.0f, ax5 = 0.0f, ax6 = 0.0f, ax7 = 0.0f;
        for (uint j = tid; j < h4; j += 128u) {
            float4 fwx = float4(as_type<bfloat4>(wx[j]));
            #define MCD_X(K) do { \
                float4 vx = x4[ulong(K) * h4 + j]; \
                sx##K += dot(vx, vx); \
                ax##K += dot(fwx, vx); \
            } while (0)
            MCD_X(0);
            if (n > 1u) { MCD_X(1); }
            if (n > 2u) { MCD_X(2); }
            if (n > 3u) { MCD_X(3); }
            if (n > 4u) { MCD_X(4); }
            if (n > 5u) { MCD_X(5); }
            if (n > 6u) { MCD_X(6); }
            if (n > 7u) { MCD_X(7); }
            #undef MCD_X
        }
        #define MCD_SX(K) do { \
            sx##K = simd_sum(sx##K); ax##K = simd_sum(ax##K); \
            if (lane == 0u) { sm_sqx[K][sg] = sx##K; sm_ax[K][sg] = ax##K; } \
        } while (0)
        MCD_SX(0);
        if (n > 1u) { MCD_SX(1); }
        if (n > 2u) { MCD_SX(2); }
        if (n > 3u) { MCD_SX(3); }
        if (n > 4u) { MCD_SX(4); }
        if (n > 5u) { MCD_SX(5); }
        if (n > 6u) { MCD_SX(6); }
        if (n > 7u) { MCD_SX(7); }
        #undef MCD_SX
    }
    {
        float sm0 = 0.0f, sm1 = 0.0f, sm2 = 0.0f, sm3 = 0.0f, sm4 = 0.0f, sm5 = 0.0f, sm6 = 0.0f, sm7 = 0.0f;
        float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f, am4 = 0.0f, am5 = 0.0f, am6 = 0.0f, am7 = 0.0f;
        for (uint j = tid; j < h4; j += 128u) {
            float4 fwm = float4(as_type<bfloat4>(wm[j]));
            #define MCD_M(K) do { \
                float4 vm = m4[ulong(K) * h4 + j]; \
                sm##K += dot(vm, vm); \
                am##K += dot(fwm, vm); \
            } while (0)
            MCD_M(0);
            if (n > 1u) { MCD_M(1); }
            if (n > 2u) { MCD_M(2); }
            if (n > 3u) { MCD_M(3); }
            if (n > 4u) { MCD_M(4); }
            if (n > 5u) { MCD_M(5); }
            if (n > 6u) { MCD_M(6); }
            if (n > 7u) { MCD_M(7); }
            #undef MCD_M
        }
        #define MCD_SM(K) do { \
            sm##K = simd_sum(sm##K); am##K = simd_sum(am##K); \
            if (lane == 0u) { sm_sqm[K][sg] = sm##K; sm_am[K][sg] = am##K; } \
        } while (0)
        MCD_SM(0);
        if (n > 1u) { MCD_SM(1); }
        if (n > 2u) { MCD_SM(2); }
        if (n > 3u) { MCD_SM(3); }
        if (n > 4u) { MCD_SM(4); }
        if (n > 5u) { MCD_SM(5); }
        if (n > 6u) { MCD_SM(6); }
        if (n > 7u) { MCD_SM(7); }
        #undef MCD_SM
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        device float *hd = reinterpret_cast<device float *>(p.hid_addr[c]);
        for (uint t = 0u; t < n; ++t) {
            float t_sq_x = simd_sum(lane < 4u ? sm_sqx[t][lane] : 0.0f);
            float t_sq_m = simd_sum(lane < 4u ? sm_sqm[t][lane] : 0.0f);
            float t_ax   = simd_sum(lane < 4u ? sm_ax[t][lane]  : 0.0f);
            float t_am   = simd_sum(lane < 4u ? sm_am[t][lane]  : 0.0f);
            if (lane == 0u) {
                float inv_x = rsqrt(t_sq_x / float(h) + p.eps);
                float inv_m = rsqrt(t_sq_m / float(h) + p.eps);
                hd[ulong(t0 + t) * p.rank + r] = t_ax * inv_x + t_am * inv_m;
            }
        }
    }
}

struct OpsMsgGateBatchParams {
    uint n_ctrls;
    uint hidden;
    uint rank;
    uint count;
    uint64_t x_addr[3];
    uint64_t msg_addr[3];
    uint64_t hid_addr[3];
    uint64_t forget_w_addr[3];
    uint64_t gain_w_addr[3];
    uint64_t out_addr[3];
    uint64_t norm_sq_addr[3];
};

// Batched MessageController forget+gain BF16 proj + tanh gate apply across 1..3 controllers x 1..8 tokens:
// Stages hid[0..count, 0..rank] into 4 KB SRAM and reads forget_w/gain_w ONCE across all tokens (0 atomics!).
kernel void ops_msg_gate_proj_apply_batch(constant OpsMsgGateBatchParams &p [[buffer(0)]],
                                          uint3 tgid [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float zs[8 * 128];
    uint c = tgid.y;
    uint t0 = tgid.z * 8u;
    if (c >= p.n_ctrls || t0 >= p.count || p.rank > 128u) return;
    uint n = min(8u, p.count - t0);
    device const float *hid = reinterpret_cast<device const float *>(p.hid_addr[c]) + ulong(t0) * p.rank;
    uint total_h = n * p.rank;
    for (uint i = tid; i < total_h; i += 128u) {
        uint t = i / p.rank;
        uint r = i - t * p.rank;
        zs[t * 128u + r] = hid[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sub_sg = lane >> 3;
    uint sub_lane = lane & 7u;
    uint row = tgid.x * 16u + sg * 4u + sub_sg;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f, f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
    if (row < p.hidden) {
        device const ushort *fw_base = reinterpret_cast<device const ushort *>(p.forget_w_addr[c]);
        device const ushort *gw_base = reinterpret_cast<device const ushort *>(p.gain_w_addr[c]);
        device const ushort4 *fw4 = reinterpret_cast<device const ushort4 *>(fw_base + ulong(row) * p.rank);
        device const ushort4 *gw4 = reinterpret_cast<device const ushort4 *>(gw_base + ulong(row) * p.rank);
        uint n4 = p.rank >> 2;
        for (uint j = sub_lane; j < n4; j += 8u) {
            uint o = j * 4u;
            float4 fwv = float4(as_type<bfloat4>(fw4[j]));
            float4 gwv = float4(as_type<bfloat4>(gw4[j]));
            #define MGB_STEP(K) do { \
                uint zo = (K) * 128u + o; \
                float4 zv = float4(zs[zo], zs[zo + 1u], zs[zo + 2u], zs[zo + 3u]); \
                f##K += dot(fwv, zv); \
                g##K += dot(gwv, zv); \
            } while (0)
            MGB_STEP(0);
            if (n > 1u) { MGB_STEP(1); }
            if (n > 2u) { MGB_STEP(2); }
            if (n > 3u) { MGB_STEP(3); }
            if (n > 4u) { MGB_STEP(4); }
            if (n > 5u) { MGB_STEP(5); }
            if (n > 6u) { MGB_STEP(6); }
            if (n > 7u) { MGB_STEP(7); }
            #undef MGB_STEP
        }
    }
    device const float *xv_base = reinterpret_cast<device const float *>(p.x_addr[c]) + ulong(t0) * p.hidden;
    device const float *mv_base = reinterpret_cast<device const float *>(p.msg_addr[c]) + ulong(t0) * p.hidden;
    device float *ov_base = reinterpret_cast<device float *>(p.out_addr[c]) + ulong(t0) * p.hidden;
    #define MGB_STORE(K) do { \
        f##K += simd_shuffle_xor(f##K, 4u); \
        f##K += simd_shuffle_xor(f##K, 2u); f##K += simd_shuffle_xor(f##K, 1u); \
        g##K += simd_shuffle_xor(g##K, 4u); \
        g##K += simd_shuffle_xor(g##K, 2u); g##K += simd_shuffle_xor(g##K, 1u); \
        if (sub_lane == 0u && row < p.hidden) { \
            ulong idx = ulong(K) * p.hidden + row; \
            ov_base[idx] = (1.0f - ops_tanh(f##K)) * xv_base[idx] + ops_tanh(g##K) * mv_base[idx]; \
        } \
    } while (0)
    MGB_STORE(0);
    if (n > 1u) { MGB_STORE(1); }
    if (n > 2u) { MGB_STORE(2); }
    if (n > 3u) { MGB_STORE(3); }
    if (n > 4u) { MGB_STORE(4); }
    if (n > 5u) { MGB_STORE(5); }
    if (n > 6u) { MGB_STORE(6); }
    if (n > 7u) { MGB_STORE(7); }
    #undef MGB_STORE
}

struct OpsNormParams {
    uint count;
    uint dim;
    uint has_gamma;
    uint has_resid;
    float eps;
    float norm_offset;
};

// RMSNorm (weighted or unweighted, optional residual add in-place before norm).
// Vectorized float4 path when dim % 4 == 0 for 4x wider DRAM/L2 loads.
kernel void ops_rms_norm(device const float *x [[buffer(0)]],
                         device float *resid [[buffer(1)]],
                         device const float *gamma [[buffer(2)]],
                         device float *out [[buffer(3)]],
                         constant OpsNormParams &p [[buffer(4)]],
                         uint tgid [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[8];
    if (tgid >= p.count) return;
    if ((p.dim & 3u) == 0u) {
        uint dim4 = p.dim >> 2;
        ulong base4 = ulong(tgid) * dim4;
        device const float4 *x4 = reinterpret_cast<device const float4 *>(x) + base4;
        device float4 *r4 = reinterpret_cast<device float4 *>(resid) + base4;
        device const float4 *g4 = reinterpret_cast<device const float4 *>(gamma);
        device float4 *o4 = reinterpret_cast<device float4 *>(out) + base4;
        float sum = 0.0f;
        for (uint i = tid; i < dim4; i += 256u) {
            float4 v = x4[i];
            if (p.has_resid != 0u) {
                v += r4[i];
                r4[i] = v;
            }
            sum += dot(v, v);
        }
        sum = simd_sum(sum);
        if (lane == 0u) sm[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float total = simd_sum(lane < 8u ? sm[lane] : 0.0f);
            if (lane == 0u) sm[0] = rsqrt(total / float(p.dim) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sm[0];
        for (uint i = tid; i < dim4; i += 256u) {
            float4 v = (p.has_resid != 0u) ? r4[i] : x4[i];
            float4 g = (p.has_gamma != 0u) ? (g4[i] + float4(p.norm_offset)) : float4(1.0f);
            o4[i] = v * inv * g;
        }
        return;
    }
    ulong base = ulong(tgid) * p.dim;
    float sum = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        float v = x[base + i];
        if (p.has_resid != 0u) {
            v += resid[base + i];
            resid[base + i] = v;
        }
        sum += v * v;
    }
    sum = simd_sum(sum);
    if (lane == 0u) sm[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (sg == 0u) {
        total = simd_sum(lane < 8u ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = rsqrt(total / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (uint i = tid; i < p.dim; i += 256u) {
        float v = (p.has_resid != 0u) ? resid[base + i] : x[base + i];
        float g = (p.has_gamma != 0u) ? (gamma[i] + p.norm_offset) : 1.0f;
        out[base + i] = v * inv * g;
    }
}

struct OpsL2ClipParams {
    uint count;
    uint n_heads;
    uint head_dim;
    uint has_scale;
    uint base_pos;
    float threshold;   // >0: L2 norm clip; <=0: unweighted RMSNorm over head_dim
    float eps;
    float log_floor;   // >0: multiply by 1 + log_alpha * ln(max((pos+1)/log_floor, 1))
    float log_alpha;
};

// Per-head fused optional learned scale + L2 norm clip (or unweighted RMSNorm) + optional log-length scale.
kernel void ops_l2_clip_scale(device float *buf [[buffer(0)]],
                              device const float *scale [[buffer(1)]],
                              constant OpsL2ClipParams &p [[buffer(2)]],
                              constant OpsTreeMeta &tm [[buffer(3)]],
                              uint2 tgid [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.count) return;
    ulong base = (ulong(t) * p.n_heads + h) * p.head_dim;
    ulong sbase = ulong(h) * p.head_dim;

    float sq = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = buf[base + d];
        if (p.has_scale != 0u) v *= scale[sbase + d];
        sq += v * v;
    }
    sq = simd_sum(sq);

    float mult = 1.0f;
    if (p.threshold > 0.0f) {
        float norm = sqrt(sq);
        mult = min(p.threshold / (norm + 1e-6f), 1.0f);
    } else {
        mult = rsqrt(sq / float(p.head_dim) + p.eps);
    }
    if (p.log_floor > 0.0f) {
        uint pos_off = (tm.tree_mode != 0u && t < 16u) ? uint(tm.depths[t]) : t;
        float ratio = float(p.base_pos + pos_off + 1u) / p.log_floor;
        if (ratio > 1.0f) {
            mult *= (1.0f + p.log_alpha * log(ratio));
        }
    }
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = buf[base + d];
        if (p.has_scale != 0u) v *= scale[sbase + d];
        buf[base + d] = v * mult;
    }
}

// Fused Q + R per-head scale + L2-clip + optional global log-length scaling in ONE dispatch!
struct OpsQrClipParams {
    uint count;
    uint nq;
    uint q_hd;
    uint r_hd;
    uint base_pos;
    float q_thresh;
    float r_thresh;
    float log_floor;
    float log_alpha;
};

kernel void ops_qr_clip_scale(device float *q_buf [[buffer(0)]],
                              device const float *q_scale [[buffer(1)]],
                              device float *r_buf [[buffer(2)]],
                              device const float *r_scale [[buffer(3)]],
                              constant OpsQrClipParams &p [[buffer(4)]],
                              constant OpsTreeMeta &tm [[buffer(5)]],
                              uint2 tgid [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.nq || t >= p.count) return;
    float lmul = 1.0f;
    if (p.log_floor > 0.0f) {
        uint pos_off = (tm.tree_mode != 0u && t < 16u) ? uint(tm.depths[t]) : t;
        float ratio = float(p.base_pos + pos_off + 1u) / p.log_floor;
        if (ratio > 1.0f) lmul = 1.0f + p.log_alpha * log(ratio);
    }
    // 1) Q head (float4 fast path for head_dim == 128, scalar fallback)
    if (p.q_hd == 128u) {
        ulong qb4 = (ulong(t) * p.nq + h) * 32ul;
        ulong sb4 = ulong(h) * 32ul;
        device float4 *q4 = reinterpret_cast<device float4 *>(q_buf) + qb4;
        device const float4 *s4 = reinterpret_cast<device const float4 *>(q_scale) + sb4;
        float4 v = q4[lane] * s4[lane];
        float sq = simd_sum(dot(v, v));
        float mult = min(p.q_thresh / (sqrt(sq) + 1e-6f), 1.0f) * lmul;
        q4[lane] = v * mult;
    } else {
        ulong qb = (ulong(t) * p.nq + h) * p.q_hd;
        ulong sb = ulong(h) * p.q_hd;
        float sq = 0.0f;
        for (uint d = lane; d < p.q_hd; d += 32u) {
            float v = q_buf[qb + d] * q_scale[sb + d];
            sq += v * v;
        }
        float mult = min(p.q_thresh / (sqrt(simd_sum(sq)) + 1e-6f), 1.0f) * lmul;
        for (uint d = lane; d < p.q_hd; d += 32u) {
            q_buf[qb + d] = q_buf[qb + d] * q_scale[sb + d] * mult;
        }
    }
    // 2) R head (d_rel <= 32 fits in 1 single lane!)
    if (p.r_hd > 0u) {
        ulong rb = (ulong(t) * p.nq + h) * p.r_hd;
        ulong rsb = ulong(h) * p.r_hd;
        float rv = (lane < p.r_hd) ? (r_buf[rb + lane] * r_scale[rsb + lane]) : 0.0f;
        float rsq = simd_sum(rv * rv);
        float rmult = min(p.r_thresh / (sqrt(rsq) + 1e-6f), 1.0f) * lmul;
        if (lane < p.r_hd) r_buf[rb + lane] = rv * rmult;
    }
}

struct OpsConvParams {
    uint count;
    uint channels;
    uint n_heads;     // used by dynamic short conv (head_dim = channels / n_heads)
    uint has_resid;
    float inv_scale;  // 1/sqrt(5) for static k=4, 1/3 for dynamic k=4
    uint save_hist;   // 1 = save [3 + count, channels] rollback history into buffer(6)
};

// Static causal depthwise k=4 ShortConvolution with rolling [3, channels] state,
// skip connection, inv_scale, optional residual add, optional fused rollback history save,
// and optional speculative tree mode (tm.tree_mode != 0, saves hist without mutating state).
// Weight layout: [channels, 4] where w[c*4 + 0] multiplies oldest tap (t-3), w[c*4 + 3] multiplies x[t].
kernel void ops_short_conv(device const float *x [[buffer(0)]],
                           device const float *weight [[buffer(1)]],
                           device float *state [[buffer(2)]],
                           device const float *resid [[buffer(3)]],
                           device float *out [[buffer(4)]],
                           constant OpsConvParams &p [[buffer(5)]],
                           device float *hist [[buffer(6)]],
                           constant OpsTreeMeta &tm [[buffer(7)]],
                           uint c [[thread_position_in_grid]]) {
    if (c >= p.channels) return;
    float w0 = weight[ulong(c) * 4u + 0u];
    float w1 = weight[ulong(c) * 4u + 1u];
    float w2 = weight[ulong(c) * 4u + 2u];
    float w3 = weight[ulong(c) * 4u + 3u];
    float s0 = state[0u * p.channels + c];
    float s1 = state[1u * p.channels + c];
    float s2 = state[2u * p.channels + c];
    if (p.save_hist != 0u) {
        hist[0u * p.channels + c] = s0;
        hist[1u * p.channels + c] = s1;
        hist[2u * p.channels + c] = s2;
    }

    if (tm.tree_mode != 0u && p.count <= 16u) {
        float vals[16];
        for (uint t = 0u; t < p.count; ++t) {
            ulong off = ulong(t) * p.channels + c;
            float xt = x[off];
            vals[t] = xt;
            if (p.save_hist != 0u) hist[ulong(3u + t) * p.channels + c] = xt;
            int p1 = int(tm.parents[t]);
            int p2 = (p1 >= 0) ? int(tm.parents[p1]) : -1;
            int p3 = (p2 >= 0) ? int(tm.parents[p2]) : -1;
            float t1 = (p1 >= 0) ? vals[p1] : s2;
            float t2 = (p2 >= 0) ? vals[p2] : ((p1 >= 0) ? s2 : s1);
            float t3 = (p3 >= 0) ? vals[p3] : ((p2 >= 0) ? s2 : ((p1 >= 0) ? s1 : s0));
            float y = (w0 * t3 + w1 * t2 + w2 * t1 + w3 * xt + xt) * p.inv_scale;
            if (p.has_resid != 0u) y += resid[off];
            out[off] = y;
        }
        return;
    }

    for (uint t = 0u; t < p.count; ++t) {
        ulong off = ulong(t) * p.channels + c;
        float xt = x[off];
        if (p.save_hist != 0u) hist[ulong(3u + t) * p.channels + c] = xt;
        float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * p.inv_scale;
        if (p.has_resid != 0u) {
            y += resid[off];
        }
        out[off] = y;
        s0 = s1;
        s1 = s2;
        s2 = xt;
    }
    state[0u * p.channels + c] = s0;
    state[1u * p.channels + c] = s1;
    state[2u * p.channels + c] = s2;
}

// 2D-parallel prefill ShortConvolution (count >= 16): all (c, t) execute concurrently (~25x faster!).
kernel void ops_short_conv_par(device const float *x [[buffer(0)]],
                               device const float *weight [[buffer(1)]],
                               device const float *state [[buffer(2)]],
                               device const float *resid [[buffer(3)]],
                               device float *out [[buffer(4)]],
                               constant OpsConvParams &p [[buffer(5)]],
                               uint2 gid [[thread_position_in_grid]]) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= p.channels || t >= p.count) return;
    ulong ch = ulong(p.channels);
    float w0 = weight[ulong(c) * 4u + 0u];
    float w1 = weight[ulong(c) * 4u + 1u];
    float w2 = weight[ulong(c) * 4u + 2u];
    float w3 = weight[ulong(c) * 4u + 3u];
    ulong off = ulong(t) * ch + c;
    float xt = x[off];
    float x1 = (t >= 1u) ? x[ulong(t - 1u) * ch + c] : state[2ul * ch + c];
    float x2 = (t >= 2u) ? x[ulong(t - 2u) * ch + c] : state[ulong(1u + t) * ch + c];
    float x3 = (t >= 3u) ? x[ulong(t - 3u) * ch + c] : state[ulong(t) * ch + c];
    float y = (w0 * x3 + w1 * x2 + w2 * x1 + w3 * xt + xt) * p.inv_scale;
    if (p.has_resid != 0u) y += resid[off];
    out[off] = y;
}

// Update rolling [3, channels] state after parallel prefill conv (requires p.count >= 3).
kernel void ops_short_conv_state(device const float *x [[buffer(0)]],
                                 device float *state [[buffer(1)]],
                                 constant OpsConvParams &p [[buffer(2)]],
                                 uint c [[thread_position_in_grid]]) {
    if (c >= p.channels) return;
    ulong ch = ulong(p.channels);
    state[0ul * ch + c] = x[ulong(p.count - 3u) * ch + c];
    state[1ul * ch + c] = x[ulong(p.count - 2u) * ch + c];
    state[2ul * ch + c] = x[ulong(p.count - 1u) * ch + c];
}

// Dynamic causal depthwise k=4 ShortConvolution (Inkling-2 global layers).
// static_w layout: [4, channels] (lag 0..3 x channels); dyn_w layout: [count, n_heads, 4].
// Exact Inkling-2 lag order: lag 0 -> x[t], lag 1 -> x[t-1], lag 2 -> x[t-2], lag 3 -> x[t-3].
kernel void ops_dyn_short_conv(device const float *x [[buffer(0)]],
                               device const float *static_w [[buffer(1)]],
                               device const float *dyn_w [[buffer(2)]],
                               device float *state [[buffer(3)]],
                               device float *out [[buffer(4)]],
                               constant OpsConvParams &p [[buffer(5)]],
                               device float *hist [[buffer(6)]],
                               constant OpsTreeMeta &tm [[buffer(7)]],
                               uint c [[thread_position_in_grid]]) {
    if (c >= p.channels) return;
    uint hd = p.channels / p.n_heads;
    uint h = c / hd;
    float sw0 = static_w[0u * p.channels + c];
    float sw1 = static_w[1u * p.channels + c];
    float sw2 = static_w[2u * p.channels + c];
    float sw3 = static_w[3u * p.channels + c];
    float s0 = state[0u * p.channels + c]; // t-3
    float s1 = state[1u * p.channels + c]; // t-2
    float s2 = state[2u * p.channels + c]; // t-1
    if (p.save_hist != 0u) {
        hist[0u * p.channels + c] = s0;
        hist[1u * p.channels + c] = s1;
        hist[2u * p.channels + c] = s2;
    }

    if (tm.tree_mode != 0u && p.count <= 16u) {
        float vals[16];
        for (uint t = 0u; t < p.count; ++t) {
            ulong off = ulong(t) * p.channels + c;
            ulong doff = (ulong(t) * p.n_heads + h) * 4u;
            float xt = x[off];
            vals[t] = xt;
            if (p.save_hist != 0u) hist[ulong(3u + t) * p.channels + c] = xt;
            int p1 = int(tm.parents[t]);
            int p2 = (p1 >= 0) ? int(tm.parents[p1]) : -1;
            int p3 = (p2 >= 0) ? int(tm.parents[p2]) : -1;
            float t1 = (p1 >= 0) ? vals[p1] : s2;
            float t2 = (p2 >= 0) ? vals[p2] : ((p1 >= 0) ? s2 : s1);
            float t3 = (p3 >= 0) ? vals[p3] : ((p2 >= 0) ? s2 : ((p1 >= 0) ? s1 : s0));
            out[off] = (xt * (sw0 + dyn_w[doff + 0u])
                      + t1 * (sw1 + dyn_w[doff + 1u])
                      + t2 * (sw2 + dyn_w[doff + 2u])
                      + t3 * (sw3 + dyn_w[doff + 3u])
                      + xt) * p.inv_scale;
        }
        return;
    }

    for (uint t = 0u; t < p.count; ++t) {
        ulong off = ulong(t) * p.channels + c;
        ulong doff = (ulong(t) * p.n_heads + h) * 4u;
        float xt = x[off];
        if (p.save_hist != 0u) hist[ulong(3u + t) * p.channels + c] = xt;
        float y = (xt * (sw0 + dyn_w[doff + 0u])
                 + s2 * (sw1 + dyn_w[doff + 1u])
                 + s1 * (sw2 + dyn_w[doff + 2u])
                 + s0 * (sw3 + dyn_w[doff + 3u])
                 + xt) * p.inv_scale;
        out[off] = y;
        s0 = s1;
        s1 = s2;
        s2 = xt;
    }
    state[0u * p.channels + c] = s0;
    state[1u * p.channels + c] = s1;
    state[2u * p.channels + c] = s2;
}

// 2D-parallel prefill Dynamic ShortConvolution (count >= 16).
kernel void ops_dyn_short_conv_par(device const float *x [[buffer(0)]],
                                   device const float *static_w [[buffer(1)]],
                                   device const float *dyn_w [[buffer(2)]],
                                   device const float *state [[buffer(3)]],
                                   device float *out [[buffer(4)]],
                                   constant OpsConvParams &p [[buffer(5)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= p.channels || t >= p.count) return;
    ulong ch = ulong(p.channels);
    uint hd = p.channels / p.n_heads;
    uint h = c / hd;
    float sw0 = static_w[0ul * ch + c];
    float sw1 = static_w[1ul * ch + c];
    float sw2 = static_w[2ul * ch + c];
    float sw3 = static_w[3ul * ch + c];
    ulong off = ulong(t) * ch + c;
    ulong doff = (ulong(t) * p.n_heads + h) * 4u;
    float xt = x[off];
    float x1 = (t >= 1u) ? x[ulong(t - 1u) * ch + c] : state[2ul * ch + c];
    float x2 = (t >= 2u) ? x[ulong(t - 2u) * ch + c] : state[ulong(1u + t) * ch + c];
    float x3 = (t >= 3u) ? x[ulong(t - 3u) * ch + c] : state[ulong(t) * ch + c];
    out[off] = (xt * (sw0 + dyn_w[doff + 0u])
              + x1 * (sw1 + dyn_w[doff + 1u])
              + x2 * (sw2 + dyn_w[doff + 2u])
              + x3 * (sw3 + dyn_w[doff + 3u])
              + xt) * p.inv_scale;
}

struct OpsAttnResParams {
    uint count;
    uint dim;
    uint n_blocks;         // number of completed blocks in `blocks` (0..16)
    uint has_partial;      // 1 = include `partial` as last state (total S = n_blocks + 1); 0 = only `blocks` (S = n_blocks)
    uint n_queries;        // 1..4
    uint normalize_values; // 1 = mix normalized keys, 0 = mix raw states
    uint pre_normalized;   // 1 = states are already unweighted-RMSNorm'd (e.g. loop message bank)
    float eps;
};

// Reusable Block Attention Residual (also serves Inkling-2 loop message retrieval).
// Barrier-reduced single-pass RMS + multi-query dot product (3 TG barriers total regardless of S!).
kernel void ops_attn_residual(device const float *blocks [[buffer(0)]],
                              device const float *partial [[buffer(1)]],
                              device const float *queries [[buffer(2)]],
                              device float *out [[buffer(3)]],
                              constant OpsAttnResParams &p [[buffer(4)]],
                              uint t [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm_sq[20][8];
    threadgroup float sm_d[4][20][8];
    threadgroup float inv_s[20];
    threadgroup float w_qs[4][20];
    if (t >= p.count) return;
    uint S = p.n_blocks + p.has_partial;
    if (S == 0u || S > 20u || p.n_queries > 4u) return;
    ulong block_stride = ulong(p.count) * p.dim;
    ulong tok_off = ulong(t) * p.dim;
    float scale = rsqrt(float(p.dim));
    bool use4 = ((p.dim & 3u) == 0u);
    uint dim4 = p.dim >> 2;

    // 1) Fused single-pass across all S blocks with ZERO barriers inside the loop!
    for (uint s = 0u; s < S; ++s) {
        device const float *src = (s < p.n_blocks)
            ? (blocks + ulong(s) * block_stride + tok_off)
            : (partial + tok_off);
        float sq = 0.0f;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        if (use4) {
            device const float4 *s4 = reinterpret_cast<device const float4 *>(src);
            device const float4 *q4 = reinterpret_cast<device const float4 *>(queries);
            for (uint d = tid; d < dim4; d += 256u) {
                float4 v = s4[d];
                if (p.pre_normalized == 0u) sq += dot(v, v);
                d0 += dot(q4[0u * dim4 + d], v);
                if (p.n_queries > 1u) d1 += dot(q4[1u * dim4 + d], v);
                if (p.n_queries > 2u) d2 += dot(q4[2u * dim4 + d], v);
                if (p.n_queries > 3u) d3 += dot(q4[3u * dim4 + d], v);
            }
        } else {
            for (uint d = tid; d < p.dim; d += 256u) {
                float v = src[d];
                if (p.pre_normalized == 0u) sq += v * v;
                d0 += queries[0u * p.dim + d] * v;
                if (p.n_queries > 1u) d1 += queries[1u * p.dim + d] * v;
                if (p.n_queries > 2u) d2 += queries[2u * p.dim + d] * v;
                if (p.n_queries > 3u) d3 += queries[3u * p.dim + d] * v;
            }
        }
        sq = simd_sum(sq);
        d0 = simd_sum(d0);
        if (p.n_queries > 1u) d1 = simd_sum(d1);
        if (p.n_queries > 2u) d2 = simd_sum(d2);
        if (p.n_queries > 3u) d3 = simd_sum(d3);
        if (lane == 0u) {
            sm_sq[s][sg] = sq;
            sm_d[0][s][sg] = d0;
            if (p.n_queries > 1u) sm_d[1][s][sg] = d1;
            if (p.n_queries > 2u) sm_d[2][s][sg] = d2;
            if (p.n_queries > 3u) sm_d[3][s][sg] = d3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel cross-SIMD reduction across all S blocks simultaneously (8 SIMDs work in parallel!)
    for (uint s = sg; s < S; s += 8u) {
        float tot_sq = (p.pre_normalized != 0u) ? 0.0f : simd_sum(lane < 8u ? sm_sq[s][lane] : 0.0f);
        float tot_d0 = simd_sum(lane < 8u ? sm_d[0][s][lane] : 0.0f);
        float tot_d1 = (p.n_queries > 1u) ? simd_sum(lane < 8u ? sm_d[1][s][lane] : 0.0f) : 0.0f;
        float tot_d2 = (p.n_queries > 2u) ? simd_sum(lane < 8u ? sm_d[2][s][lane] : 0.0f) : 0.0f;
        float tot_d3 = (p.n_queries > 3u) ? simd_sum(lane < 8u ? sm_d[3][s][lane] : 0.0f) : 0.0f;
        if (lane == 0u) {
            float inv = (p.pre_normalized != 0u) ? 1.0f : rsqrt(tot_sq / float(p.dim) + p.eps);
            inv_s[s] = inv;
            float sc = inv * scale;
            w_qs[0][s] = tot_d0 * sc;
            if (p.n_queries > 1u) w_qs[1][s] = tot_d1 * sc;
            if (p.n_queries > 2u) w_qs[2][s] = tot_d2 * sc;
            if (p.n_queries > 3u) w_qs[3][s] = tot_d3 * sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2) Softmax over s in 0..S-1 for each query q (1 thread per query in parallel!).
    if (tid < p.n_queries) {
        uint q = tid;
        float mx = w_qs[q][0];
        for (uint s = 1u; s < S; ++s) mx = max(mx, w_qs[q][s]);
        float denom = 0.0f;
        for (uint s = 0u; s < S; ++s) {
            float e = exp(w_qs[q][s] - mx);
            w_qs[q][s] = e;
            denom += e;
        }
        float inv_d = 1.0f / denom;
        for (uint s = 0u; s < S; ++s) {
            float w = w_qs[q][s] * inv_d;
            if (p.normalize_values != 0u) w *= inv_s[s];
            w_qs[q][s] = w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3) Single-pass weighted combination across all queries simultaneously (reads each block ONCE!).
    if (use4) {
        device float4 *o0 = reinterpret_cast<device float4 *>(out + 0u * block_stride + tok_off);
        device float4 *o1 = reinterpret_cast<device float4 *>(out + 1u * block_stride + tok_off);
        device float4 *o2 = reinterpret_cast<device float4 *>(out + 2u * block_stride + tok_off);
        device float4 *o3 = reinterpret_cast<device float4 *>(out + 3u * block_stride + tok_off);
        for (uint d = tid; d < dim4; d += 256u) {
            float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
            for (uint s = 0u; s < S; ++s) {
                device const float4 *s4 = reinterpret_cast<device const float4 *>(
                    (s < p.n_blocks) ? (blocks + ulong(s) * block_stride + tok_off) : (partial + tok_off));
                float4 v = s4[d];
                a0 += w_qs[0][s] * v;
                if (p.n_queries > 1u) a1 += w_qs[1][s] * v;
                if (p.n_queries > 2u) a2 += w_qs[2][s] * v;
                if (p.n_queries > 3u) a3 += w_qs[3][s] * v;
            }
            o0[d] = a0;
            if (p.n_queries > 1u) o1[d] = a1;
            if (p.n_queries > 2u) o2[d] = a2;
            if (p.n_queries > 3u) o3[d] = a3;
        }
    } else {
        for (uint d = tid; d < p.dim; d += 256u) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint s = 0u; s < S; ++s) {
                device const float *src = (s < p.n_blocks)
                    ? (blocks + ulong(s) * block_stride + tok_off)
                    : (partial + tok_off);
                float v = src[d];
                a0 += w_qs[0][s] * v;
                if (p.n_queries > 1u) a1 += w_qs[1][s] * v;
                if (p.n_queries > 2u) a2 += w_qs[2][s] * v;
                if (p.n_queries > 3u) a3 += w_qs[3][s] * v;
            }
            out[0u * block_stride + tok_off + d] = a0;
            if (p.n_queries > 1u) out[1u * block_stride + tok_off + d] = a1;
            if (p.n_queries > 2u) out[2u * block_stride + tok_off + d] = a2;
            if (p.n_queries > 3u) out[3u * block_stride + tok_off + d] = a3;
        }
    }
}

// Multi-TG decode Block Attention Residual with optional fused RMSNorm writeback!
// Grid: (count, n_queries, 1), TG = 256 -> runs all 3-4 queries on separate GPU cores in parallel
// and eliminates standalone input_norm / q,k,v_norm / post_attn_norm / final_norm dispatches!
struct OpsAttnResFastParams {
    uint count;
    uint dim;
    uint n_blocks;
    uint has_partial;
    uint n_queries;
    uint normalize_values;
    uint pre_normalized;
    float eps;
    uint has_norm;
    float norm_eps;
    uint64_t gamma_addr[4];
    uint64_t out_addr[4];
};

// Low-SRAM (360 B -> 4x occupancy!) single-read register AttnResidual for S <= 5 && dim4 <= 768 (ALL counts 1..2048!).
kernel void ops_attn_residual_reg(device const float *blocks [[buffer(0)]],
                                  device const float *partial [[buffer(1)]],
                                  device const float *queries [[buffer(2)]],
                                  constant OpsAttnResFastParams &p [[buffer(3)]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm_sq[5][8];
    threadgroup float sm_d[5][8];
    threadgroup float inv_s[5];
    threadgroup float w_s[5];
    uint t = tgid.x;
    uint q = tgid.y;
    if (t >= p.count || q >= p.n_queries) return;
    uint S = p.n_blocks + p.has_partial;
    uint dim4 = p.dim >> 2;
    if (S == 0u || S > 5u || dim4 > 768u) return;
    ulong block_stride = ulong(p.count) * p.dim;
    ulong tok_off = ulong(t) * p.dim;
    float scale = rsqrt(float(p.dim));
    device const float4 *q4 = reinterpret_cast<device const float4 *>(queries + ulong(q) * p.dim);

    float4 qv0 = (tid < dim4) ? q4[tid] : float4(0.0f);
    float4 qv1 = (tid + 256u < dim4) ? q4[tid + 256u] : float4(0.0f);
    float4 qv2 = (tid + 512u < dim4) ? q4[tid + 512u] : float4(0.0f);
    float4 vreg[5][3];
    for (uint s = 0u; s < S; ++s) {
        device const float4 *s4 = reinterpret_cast<device const float4 *>(
            (s < p.n_blocks) ? (blocks + ulong(s) * block_stride + tok_off) : (partial + tok_off));
        float sq = 0.0f, d0 = 0.0f;
        if (tid < dim4) {
            float4 v = s4[tid]; vreg[s][0] = v;
            if (p.pre_normalized == 0u) sq += dot(v, v);
            d0 += dot(qv0, v);
        }
        if (tid + 256u < dim4) {
            float4 v = s4[tid + 256u]; vreg[s][1] = v;
            if (p.pre_normalized == 0u) sq += dot(v, v);
            d0 += dot(qv1, v);
        }
        if (tid + 512u < dim4) {
            float4 v = s4[tid + 512u]; vreg[s][2] = v;
            if (p.pre_normalized == 0u) sq += dot(v, v);
            d0 += dot(qv2, v);
        }
        sq = simd_sum(sq);
        d0 = simd_sum(d0);
        if (lane == 0u) { sm_sq[s][sg] = sq; sm_d[s][sg] = d0; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < S) {
        float tot_sq = (p.pre_normalized != 0u) ? 0.0f : simd_sum(lane < 8u ? sm_sq[sg][lane] : 0.0f);
        float tot_d0 = simd_sum(lane < 8u ? sm_d[sg][lane] : 0.0f);
        if (lane == 0u) {
            float inv = (p.pre_normalized != 0u) ? 1.0f : rsqrt(tot_sq / float(p.dim) + p.eps);
            inv_s[sg] = inv;
            w_s[sg] = tot_d0 * inv * scale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mx = w_s[0];
        for (uint s = 1u; s < S; ++s) mx = max(mx, w_s[s]);
        float denom = 0.0f;
        for (uint s = 0u; s < S; ++s) { float e = exp(w_s[s] - mx); w_s[s] = e; denom += e; }
        float inv_d = 1.0f / denom;
        for (uint s = 0u; s < S; ++s) {
            float w = w_s[s] * inv_d;
            if (p.normalize_values != 0u) w *= inv_s[s];
            w_s[s] = w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f);
    for (uint s = 0u; s < S; ++s) {
        float w = w_s[s];
        if (tid < dim4) a0 += w * vreg[s][0];
        if (tid + 256u < dim4) a1 += w * vreg[s][1];
        if (tid + 512u < dim4) a2 += w * vreg[s][2];
    }
    device float4 *o4 = reinterpret_cast<device float4 *>(p.out_addr[q]) + ulong(t) * dim4;
    if (p.has_norm != 0u && p.gamma_addr[q] != 0ul) {
        float osq = 0.0f;
        if (tid < dim4) osq += dot(a0, a0);
        if (tid + 256u < dim4) osq += dot(a1, a1);
        if (tid + 512u < dim4) osq += dot(a2, a2);
        osq = simd_sum(osq);
        if (lane == 0u) sm_sq[0][sg] = osq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 8u ? sm_sq[0][lane] : 0.0f);
            if (lane == 0u) inv_s[0] = rsqrt(tot / float(p.dim) + p.norm_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = inv_s[0];
        device const float4 *g4 = reinterpret_cast<device const float4 *>(p.gamma_addr[q]);
        if (tid < dim4) o4[tid] = a0 * inv * g4[tid];
        if (tid + 256u < dim4) o4[tid + 256u] = a1 * inv * g4[tid + 256u];
        if (tid + 512u < dim4) o4[tid + 512u] = a2 * inv * g4[tid + 512u];
    } else {
        if (tid < dim4) o4[tid] = a0;
        if (tid + 256u < dim4) o4[tid + 256u] = a1;
        if (tid + 512u < dim4) o4[tid + 512u] = a2;
    }
}

kernel void ops_attn_residual_fast(device const float *blocks [[buffer(0)]],
                                   device const float *partial [[buffer(1)]],
                                   device const float *queries [[buffer(2)]],
                                   constant OpsAttnResFastParams &p [[buffer(3)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm_sq[20][8];
    threadgroup float sm_d[20][8];
    threadgroup float inv_s[20];
    threadgroup float w_s[20];
    uint t = tgid.x;
    uint q = tgid.y;
    if (t >= p.count || q >= p.n_queries) return;
    uint S = p.n_blocks + p.has_partial;
    if (S == 0u || S > 20u) return;
    ulong block_stride = ulong(p.count) * p.dim;
    ulong tok_off = ulong(t) * p.dim;
    float scale = rsqrt(float(p.dim));
    uint dim4 = p.dim >> 2;
    device const float4 *q4 = reinterpret_cast<device const float4 *>(queries + ulong(q) * p.dim);

    // Zero-SRAM-bloat, zero-register-spill path (1.4 KB SRAM -> 6+ TGs/core on M5!):
    // Reads L1-resident blocks/partial cleanly without 60-reg vreg[5][3] or 16 KB tmp_out[4096].
    for (uint s = 0u; s < S; ++s) {
        device const float4 *s4 = reinterpret_cast<device const float4 *>(
            (s < p.n_blocks) ? (blocks + ulong(s) * block_stride + tok_off) : (partial + tok_off));
        float sq = 0.0f, d0 = 0.0f;
        for (uint d = tid; d < dim4; d += 256u) {
            float4 v = s4[d];
            if (p.pre_normalized == 0u) sq += dot(v, v);
            d0 += dot(q4[d], v);
        }
        sq = simd_sum(sq);
        d0 = simd_sum(d0);
        if (lane == 0u) { sm_sq[s][sg] = sq; sm_d[s][sg] = d0; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = sg; s < S; s += 8u) {
        float tot_sq = (p.pre_normalized != 0u) ? 0.0f : simd_sum(lane < 8u ? sm_sq[s][lane] : 0.0f);
        float tot_d0 = simd_sum(lane < 8u ? sm_d[s][lane] : 0.0f);
        if (lane == 0u) {
            float inv = (p.pre_normalized != 0u) ? 1.0f : rsqrt(tot_sq / float(p.dim) + p.eps);
            inv_s[s] = inv;
            w_s[s] = tot_d0 * inv * scale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float mx = w_s[0];
        for (uint s = 1u; s < S; ++s) mx = max(mx, w_s[s]);
        float denom = 0.0f;
        for (uint s = 0u; s < S; ++s) { float e = exp(w_s[s] - mx); w_s[s] = e; denom += e; }
        float inv_d = 1.0f / denom;
        for (uint s = 0u; s < S; ++s) {
            float w = w_s[s] * inv_d;
            if (p.normalize_values != 0u) w *= inv_s[s];
            w_s[s] = w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float4 *o4 = reinterpret_cast<device float4 *>(p.out_addr[q]) + ulong(t) * dim4;
    bool fuse_norm = (p.has_norm != 0u && p.gamma_addr[q] != 0ul);
    if (dim4 <= 768u) {
        float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f);
        for (uint s = 0u; s < S; ++s) {
            float w = w_s[s];
            device const float4 *s4 = reinterpret_cast<device const float4 *>(
                (s < p.n_blocks) ? (blocks + ulong(s) * block_stride + tok_off) : (partial + tok_off));
            if (tid < dim4) a0 = fma(w, s4[tid], a0);
            if (tid + 256u < dim4) a1 = fma(w, s4[tid + 256u], a1);
            if (tid + 512u < dim4) a2 = fma(w, s4[tid + 512u], a2);
        }
        if (fuse_norm) {
            float osq = 0.0f;
            if (tid < dim4) osq += dot(a0, a0);
            if (tid + 256u < dim4) osq += dot(a1, a1);
            if (tid + 512u < dim4) osq += dot(a2, a2);
            osq = simd_sum(osq);
            if (lane == 0u) sm_sq[0][sg] = osq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum(lane < 8u ? sm_sq[0][lane] : 0.0f);
                if (lane == 0u) inv_s[0] = rsqrt(tot / float(p.dim) + p.norm_eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = inv_s[0];
            device const float4 *g4 = reinterpret_cast<device const float4 *>(p.gamma_addr[q]);
            if (tid < dim4) o4[tid] = a0 * inv * g4[tid];
            if (tid + 256u < dim4) o4[tid + 256u] = a1 * inv * g4[tid + 256u];
            if (tid + 512u < dim4) o4[tid + 512u] = a2 * inv * g4[tid + 512u];
        } else {
            if (tid < dim4) o4[tid] = a0;
            if (tid + 256u < dim4) o4[tid + 256u] = a1;
            if (tid + 512u < dim4) o4[tid + 512u] = a2;
        }
    } else if (fuse_norm) {
        float osq = 0.0f;
        for (uint d = tid; d < dim4; d += 256u) {
            float4 acc = float4(0.0f);
            for (uint s = 0u; s < S; ++s) {
                device const float4 *s4 = reinterpret_cast<device const float4 *>(
                    (s < p.n_blocks) ? (blocks + ulong(s) * block_stride + tok_off) : (partial + tok_off));
                acc += w_s[s] * s4[d];
            }
            o4[d] = acc;
            osq += dot(acc, acc);
        }
        osq = simd_sum(osq);
        if (lane == 0u) sm_sq[0][sg] = osq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 8u ? sm_sq[0][lane] : 0.0f);
            if (lane == 0u) inv_s[0] = rsqrt(tot / float(p.dim) + p.norm_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = inv_s[0];
        device const float4 *g4 = reinterpret_cast<device const float4 *>(p.gamma_addr[q]);
        for (uint d = tid; d < dim4; d += 256u) {
            o4[d] = o4[d] * inv * g4[d];
        }
    } else {
        for (uint d = tid; d < dim4; d += 256u) {
            float4 acc = float4(0.0f);
            for (uint s = 0u; s < S; ++s) {
                device const float4 *s4 = reinterpret_cast<device const float4 *>(
                    (s < p.n_blocks) ? (blocks + ulong(s) * block_stride + tok_off) : (partial + tok_off));
                acc += w_s[s] * s4[d];
            }
            o4[d] = acc;
        }
    }
}

// Concatenate [rms_norm_unweighted(x), rms_norm_unweighted(msg)] -> pair[count, 2*dim] (float4 vectorized).
kernel void ops_message_pair_norm(device const float *x [[buffer(0)]],
                                  device const float *msg [[buffer(1)]],
                                  device float *pair [[buffer(2)]],
                                  constant OpsNormParams &p [[buffer(3)]],
                                  uint t [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm_x[8], sm_m[8];
    if (t >= p.count) return;
    if ((p.dim & 3u) == 0u) {
        uint dim4 = p.dim >> 2;
        device const float4 *x4 = reinterpret_cast<device const float4 *>(x) + ulong(t) * dim4;
        device const float4 *m4 = reinterpret_cast<device const float4 *>(msg) + ulong(t) * dim4;
        device float4 *p4 = reinterpret_cast<device float4 *>(pair) + ulong(t) * (2u * dim4);
        float sx = 0.0f, smv = 0.0f;
        for (uint d = tid; d < dim4; d += 256u) {
            float4 vx = x4[d];
            float4 vm = m4[d];
            sx += dot(vx, vx);
            smv += dot(vm, vm);
        }
        sx = simd_sum(sx);
        smv = simd_sum(smv);
        if (lane == 0u) { sm_x[sg] = sx; sm_m[sg] = smv; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tx = simd_sum(lane < 8u ? sm_x[lane] : 0.0f);
            float tm = simd_sum(lane < 8u ? sm_m[lane] : 0.0f);
            if (lane == 0u) {
                sm_x[0] = rsqrt(tx / float(p.dim) + p.eps);
                sm_m[0] = rsqrt(tm / float(p.dim) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ix = sm_x[0], im = sm_m[0];
        for (uint d = tid; d < dim4; d += 256u) {
            p4[d] = x4[d] * ix;
            p4[dim4 + d] = m4[d] * im;
        }
        return;
    }
    ulong base = ulong(t) * p.dim;
    float sx = 0.0f, smv = 0.0f;
    for (uint d = tid; d < p.dim; d += 256u) {
        float vx = x[base + d];
        float vm = msg[base + d];
        sx += vx * vx;
        smv += vm * vm;
    }
    sx = simd_sum(sx);
    smv = simd_sum(smv);
    if (lane == 0u) { sm_x[sg] = sx; sm_m[sg] = smv; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tx = simd_sum(lane < 8u ? sm_x[lane] : 0.0f);
        float tm = simd_sum(lane < 8u ? sm_m[lane] : 0.0f);
        if (lane == 0u) {
            sm_x[0] = rsqrt(tx / float(p.dim) + p.eps);
            sm_m[0] = rsqrt(tm / float(p.dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ix = sm_x[0], im = sm_m[0];
    ulong pbase = ulong(t) * (2u * p.dim);
    for (uint d = tid; d < p.dim; d += 256u) {
        pair[pbase + d] = x[base + d] * ix;
        pair[pbase + p.dim + d] = msg[base + d] * im;
    }
}

// Apply message gate: out[i] = (1 - tanh(forget[i])) * x[i] + tanh(gain[i]) * msg[i].
kernel void ops_message_gate_apply(device const float *x [[buffer(0)]],
                                   device const float *msg [[buffer(1)]],
                                   device const float *forget [[buffer(2)]],
                                   device const float *gain [[buffer(3)]],
                                   device float *out [[buffer(4)]],
                                   constant uint &total [[buffer(5)]],
                                   uint gid [[thread_position_in_grid]]) {
    if (gid >= total) return;
    float f = ops_tanh(forget[gid]);
    float g = ops_tanh(gain[gid]);
    out[gid] = (1.0f - f) * x[gid] + g * msg[gid];
}

// Elementwise sigmoid gate multiply: out[i] = x[i] * sigmoid(gate[i]).
kernel void ops_sigmoid_gate_mul(device float *x [[buffer(0)]],
                                 device const float *gate [[buffer(1)]],
                                 constant uint &total [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= total) return;
    float g = gate[gid];
    x[gid] = x[gid] / (1.0f + exp(-g));
}

// ============================================================================
// Unified GQA + Sliding Window + Banded Relative Bias + Attention Sink
// + FP16 / INT8 KV Cache (`ops_kv_write`, `ops_attn_flash`, `ops_attn_split_*`)
// ============================================================================

struct OpsAttnParams {
    uint count;        // query length M
    uint base_pos;     // logical position of query 0
    uint nq;           // query heads
    uint nk;           // kv heads
    uint head_dim;     // e.g. 128
    uint kv_cap;       // allocated slots in KV buffer (sliding + chunk if sliding > 0 else max_ctx)
    uint sliding;      // 0 = full causal; >0 = sliding window ring size
    uint d_rel;        // 0 = no relative bias; e.g. 16 for Inkling-2
    uint rel_extent;   // e.g. 1024
    uint has_sink;     // 1 = per-query-head sink logit
    uint has_gate;     // 1 = fuse out * sigmoid(gate)
    uint kv_int8;      // 0 = FP16 KV; 1 = per-head symmetric INT8 KV + half scale
    float scale;       // rsqrt(head_dim)
    uint splits;       // split-K partitions for long-context decode
    float k_clip_thresh; // >0: fuse per-head K L2-norm clip directly in ops_kv_write (0 = off)
    float v_norm_eps;    // >0: fuse per-head unweighted V RMSNorm directly in ops_kv_write (0 = off)
};

// Write K and V for `count` tokens into FP16 or INT8 KV cache (linear or sliding ring),
// with optional fused K L2-norm clipping & unweighted V RMSNorm in registers (0 extra barriers!).
// FP16 layout: k_buf / v_buf are `half[kv_cap, nk, head_dim]`.
// INT8 layout: k_buf / v_buf are `char[kv_cap, nk, head_dim]`, k_sc / v_sc are `half[kv_cap, nk]`.
kernel void ops_kv_write(device const float *k_in [[buffer(0)]],
                         device const float *v_in [[buffer(1)]],
                         device uchar *k_cache [[buffer(2)]],
                         device uchar *v_cache [[buffer(3)]],
                         device half *k_scales [[buffer(4)]],
                         device half *v_scales [[buffer(5)]],
                         constant OpsAttnParams &p [[buffer(6)]],
                         uint2 tgid [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint kh = tgid.x;
    uint t = tgid.y;
    if (kh >= p.nk || t >= p.count) return;
    uint pos = p.base_pos + t;
    uint slot = (p.sliding > 0u) ? (pos % p.kv_cap) : pos;
    if (slot >= p.kv_cap) return;
    ulong src_off = (ulong(t) * p.nk + kh) * p.head_dim;
    ulong dst_off = (ulong(slot) * p.nk + kh) * p.head_dim;

    if (p.head_dim <= 256u) {
        float kv[8] = {};
        float vv[8] = {};
        uint elems = (p.head_dim + 31u) / 32u;
        float ksq = 0.0f, vsq = 0.0f;
        for (uint e = 0u; e < elems; ++e) {
            uint d = e * 32u + lane;
            if (d < p.head_dim) {
                float fk = k_in[src_off + d];
                float fv = v_in[src_off + d];
                kv[e] = fk;
                vv[e] = fv;
                if (p.k_clip_thresh > 0.0f) ksq += fk * fk;
                if (p.v_norm_eps > 0.0f) vsq += fv * fv;
            }
        }
        float k_mult = 1.0f;
        if (p.k_clip_thresh > 0.0f) {
            float knorm = sqrt(simd_sum(ksq));
            k_mult = min(p.k_clip_thresh / (knorm + 1e-6f), 1.0f);
        }
        float v_mult = 1.0f;
        if (p.v_norm_eps > 0.0f) {
            v_mult = rsqrt(simd_sum(vsq) / float(p.head_dim) + p.v_norm_eps);
        }
        if (p.kv_int8 == 0u) {
            device half *kd = reinterpret_cast<device half *>(k_cache) + dst_off;
            device half *vd = reinterpret_cast<device half *>(v_cache) + dst_off;
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) {
                    kd[d] = half(clamp(kv[e] * k_mult, -65504.0f, 65504.0f));
                    vd[d] = half(clamp(vv[e] * v_mult, -65504.0f, 65504.0f));
                }
            }
        } else {
            float kmax = 0.0f, vmax = 0.0f;
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) {
                    kv[e] *= k_mult;
                    vv[e] *= v_mult;
                    kmax = max(kmax, fabs(kv[e]));
                    vmax = max(vmax, fabs(vv[e]));
                }
            }
            kmax = simd_max(kmax);
            vmax = simd_max(vmax);
            float ks = (kmax > 0.0f) ? (kmax / 127.0f) : 1.0f;
            float vs = (vmax > 0.0f) ? (vmax / 127.0f) : 1.0f;
            float iks = (kmax > 0.0f) ? (127.0f / kmax) : 0.0f;
            float ivs = (vmax > 0.0f) ? (127.0f / vmax) : 0.0f;
            if (lane == 0u) {
                k_scales[ulong(slot) * p.nk + kh] = half(ks);
                v_scales[ulong(slot) * p.nk + kh] = half(vs);
            }
            device char *kd = reinterpret_cast<device char *>(k_cache) + dst_off;
            device char *vd = reinterpret_cast<device char *>(v_cache) + dst_off;
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) {
                    kd[d] = char(rint(clamp(kv[e] * iks, -127.0f, 127.0f)));
                    vd[d] = char(rint(clamp(vv[e] * ivs, -127.0f, 127.0f)));
                }
            }
        }
        return;
    }

    float k_mult = 1.0f;
    if (p.k_clip_thresh > 0.0f) {
        float ksq = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) { float fk = k_in[src_off + d]; ksq += fk * fk; }
        k_mult = min(p.k_clip_thresh / (sqrt(simd_sum(ksq)) + 1e-6f), 1.0f);
    }
    float v_mult = 1.0f;
    if (p.v_norm_eps > 0.0f) {
        float vsq = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) { float fv = v_in[src_off + d]; vsq += fv * fv; }
        v_mult = rsqrt(simd_sum(vsq) / float(p.head_dim) + p.v_norm_eps);
    }
    if (p.kv_int8 == 0u) {
        device half *kd = reinterpret_cast<device half *>(k_cache) + dst_off;
        device half *vd = reinterpret_cast<device half *>(v_cache) + dst_off;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            kd[d] = half(clamp(k_in[src_off + d] * k_mult, -65504.0f, 65504.0f));
            vd[d] = half(clamp(v_in[src_off + d] * v_mult, -65504.0f, 65504.0f));
        }
    } else {
        float kmax = 0.0f, vmax = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            kmax = max(kmax, fabs(k_in[src_off + d] * k_mult));
            vmax = max(vmax, fabs(v_in[src_off + d] * v_mult));
        }
        kmax = simd_max(kmax);
        vmax = simd_max(vmax);
        float ks = (kmax > 0.0f) ? (kmax / 127.0f) : 1.0f;
        float vs = (vmax > 0.0f) ? (vmax / 127.0f) : 1.0f;
        float iks = (kmax > 0.0f) ? (127.0f / kmax) : 0.0f;
        float ivs = (vmax > 0.0f) ? (127.0f / vmax) : 0.0f;
        if (lane == 0u) {
            k_scales[ulong(slot) * p.nk + kh] = half(ks);
            v_scales[ulong(slot) * p.nk + kh] = half(vs);
        }
        device char *kd = reinterpret_cast<device char *>(k_cache) + dst_off;
        device char *vd = reinterpret_cast<device char *>(v_cache) + dst_off;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            kd[d] = char(rint(clamp(k_in[src_off + d] * k_mult * iks, -127.0f, 127.0f)));
            vd[d] = char(rint(clamp(v_in[src_off + d] * v_mult * ivs, -127.0f, 127.0f)));
        }
    }
}

// Parallel 0-SRAM K/V static/dynamic k=4 ShortConv + K L2-clip + V RMSNorm + KV write for tree verify & count==1!
// Grid: (nk, count, 1) -> up to 120 TGs on 40 cores (15x parallelism vs 8-TG serial loop, 0 B SRAM).
// Safe because `k_state`/`v_state` are read-only in tree mode (restored on accept) and single-token when count==1.
kernel void ops_kv_conv_write_par(device const float *k_in [[buffer(0)]],
                                  device const float *v_in [[buffer(1)]],
                                  device uchar *k_cache [[buffer(2)]],
                                  device uchar *v_cache [[buffer(3)]],
                                  device half *k_scales [[buffer(4)]],
                                  device half *v_scales [[buffer(5)]],
                                  device const float *k_w [[buffer(6)]],
                                  device const float *v_w [[buffer(7)]],
                                  device float *k_state [[buffer(8)]],
                                  device float *v_state [[buffer(9)]],
                                  device const float *dyn_kw [[buffer(10)]],
                                  device const float *dyn_vw [[buffer(11)]],
                                  constant OpsAttnParams &p [[buffer(12)]],
                                  device float *k_hist [[buffer(13)]],
                                  device float *v_hist [[buffer(14)]],
                                  constant OpsTreeMeta &tm [[buffer(15)]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    uint kh = tgid.x;
    uint t = tgid.y;
    if (kh >= p.nk || t >= p.count || p.count == 0u || p.count > 16u || p.head_dim > 256u) return;
    bool tree = (tm.tree_mode != 0u);
    if (!tree && p.count > 1u) return;
    uint ch = p.nk * p.head_dim;
    bool is_dyn = ((p.splits & 1u) != 0u);
    bool save_hist = (((p.splits >> 1) & 1u) != 0u);
    bool pow2_cap = (p.sliding > 0u) && ((p.kv_cap & (p.kv_cap - 1u)) == 0u);
    uint cap_mask = p.kv_cap - 1u;
    float inv_sc = is_dyn ? (1.0f / 3.0f) : 0.4472135955f;

    uint pos = p.base_pos + t;
    uint slot = (p.sliding > 0u) ? (pow2_cap ? (pos & cap_mask) : (pos % p.kv_cap)) : pos;
    if (slot >= p.kv_cap) return;
    ulong dst_off = (ulong(slot) * p.nk + kh) * p.head_dim;

    float dkw0 = 0.0f, dkw1 = 0.0f, dkw2 = 0.0f, dkw3 = 0.0f;
    float dvw0 = 0.0f, dvw1 = 0.0f, dvw2 = 0.0f, dvw3 = 0.0f;
    if (is_dyn) {
        ulong doff = (ulong(t) * p.nk + kh) * 4u;
        dkw0 = dyn_kw[doff + 0u]; dkw1 = dyn_kw[doff + 1u]; dkw2 = dyn_kw[doff + 2u]; dkw3 = dyn_kw[doff + 3u];
        dvw0 = dyn_vw[doff + 0u]; dvw1 = dyn_vw[doff + 1u]; dvw2 = dyn_vw[doff + 2u]; dvw3 = dyn_vw[doff + 3u];
    }
    int p1 = tree ? int(tm.parents[t]) : -1;
    int p2 = (tree && p1 >= 0) ? int(tm.parents[p1]) : -1;
    int p3 = (tree && p2 >= 0) ? int(tm.parents[p2]) : -1;

    uint elems = (p.head_dim + 31u) / 32u;
    float kv[8] = {};
    float vv[8] = {};
    float ksq = 0.0f, vsq = 0.0f;
    for (uint e = 0u; e < elems; ++e) {
        uint d = e * 32u + lane;
        if (d < p.head_dim) {
            uint c = kh * p.head_dim + d;
            float xk = k_in[ulong(t) * ch + c];
            float xv = v_in[ulong(t) * ch + c];
            float ks0 = k_state[0u * ch + c], ks1 = k_state[1u * ch + c], ks2 = k_state[2u * ch + c];
            float vs0 = v_state[0u * ch + c], vs1 = v_state[1u * ch + c], vs2 = v_state[2u * ch + c];
            if (save_hist) {
                if (t == 0u) {
                    k_hist[0u * ch + c] = ks0; k_hist[1u * ch + c] = ks1; k_hist[2u * ch + c] = ks2;
                    v_hist[0u * ch + c] = vs0; v_hist[1u * ch + c] = vs1; v_hist[2u * ch + c] = vs2;
                }
                k_hist[ulong(3u + t) * ch + c] = xk;
                v_hist[ulong(3u + t) * ch + c] = xv;
            }
            float kt1 = (p1 >= 0) ? k_in[ulong(p1) * ch + c] : ks2;
            float kt2 = (p2 >= 0) ? k_in[ulong(p2) * ch + c] : ((p1 >= 0) ? ks2 : ks1);
            float kt3 = (p3 >= 0) ? k_in[ulong(p3) * ch + c] : ((p2 >= 0) ? ks2 : ((p1 >= 0) ? ks1 : ks0));
            float vt1 = (p1 >= 0) ? v_in[ulong(p1) * ch + c] : vs2;
            float vt2 = (p2 >= 0) ? v_in[ulong(p2) * ch + c] : ((p1 >= 0) ? vs2 : vs1);
            float vt3 = (p3 >= 0) ? v_in[ulong(p3) * ch + c] : ((p2 >= 0) ? vs2 : ((p1 >= 0) ? vs1 : vs0));
            if (!tree) {
                k_state[0u * ch + c] = ks1; k_state[1u * ch + c] = ks2; k_state[2u * ch + c] = xk;
                v_state[0u * ch + c] = vs1; v_state[1u * ch + c] = vs2; v_state[2u * ch + c] = xv;
            }
            float fk, fv;
            if (!is_dyn) {
                float kw0 = k_w[ulong(c) * 4u + 0u], kw1 = k_w[ulong(c) * 4u + 1u];
                float kw2 = k_w[ulong(c) * 4u + 2u], kw3 = k_w[ulong(c) * 4u + 3u];
                float vw0 = v_w[ulong(c) * 4u + 0u], vw1 = v_w[ulong(c) * 4u + 1u];
                float vw2 = v_w[ulong(c) * 4u + 2u], vw3 = v_w[ulong(c) * 4u + 3u];
                fk = (kw0 * kt3 + kw1 * kt2 + kw2 * kt1 + kw3 * xk + xk) * inv_sc;
                fv = (vw0 * vt3 + vw1 * vt2 + vw2 * vt1 + vw3 * xv + xv) * inv_sc;
            } else {
                float kw0 = k_w[0u * ch + c], kw1 = k_w[1u * ch + c];
                float kw2 = k_w[2u * ch + c], kw3 = k_w[3u * ch + c];
                float vw0 = v_w[0u * ch + c], vw1 = v_w[1u * ch + c];
                float vw2 = v_w[2u * ch + c], vw3 = v_w[3u * ch + c];
                fk = (xk * (kw0 + dkw0) + kt1 * (kw1 + dkw1) + kt2 * (kw2 + dkw2) + kt3 * (kw3 + dkw3) + xk) * inv_sc;
                fv = (xv * (vw0 + dvw0) + vt1 * (vw1 + dvw1) + vt2 * (vw2 + dvw2) + vt3 * (vw3 + dvw3) + xv) * inv_sc;
            }
            kv[e] = fk;
            vv[e] = fv;
            if (p.k_clip_thresh > 0.0f) ksq += fk * fk;
            if (p.v_norm_eps > 0.0f) vsq += fv * fv;
        }
    }
    float k_mult = (p.k_clip_thresh > 0.0f) ? min(p.k_clip_thresh / (sqrt(simd_sum(ksq)) + 1e-6f), 1.0f) : 1.0f;
    float v_mult = (p.v_norm_eps > 0.0f) ? rsqrt(simd_sum(vsq) / float(p.head_dim) + p.v_norm_eps) : 1.0f;
    if (p.kv_int8 == 0u) {
        device half *kd = reinterpret_cast<device half *>(k_cache) + dst_off;
        device half *vd = reinterpret_cast<device half *>(v_cache) + dst_off;
        for (uint e = 0u; e < elems; ++e) {
            uint d = e * 32u + lane;
            if (d < p.head_dim) {
                kd[d] = half(clamp(kv[e] * k_mult, -65504.0f, 65504.0f));
                vd[d] = half(clamp(vv[e] * v_mult, -65504.0f, 65504.0f));
            }
        }
    } else {
        float kmax = 0.0f, vmax = 0.0f;
        for (uint e = 0u; e < elems; ++e) {
            uint d = e * 32u + lane;
            if (d < p.head_dim) {
                kv[e] *= k_mult; vv[e] *= v_mult;
                kmax = max(kmax, fabs(kv[e]));
                vmax = max(vmax, fabs(vv[e]));
            }
        }
        kmax = simd_max(kmax);
        vmax = simd_max(vmax);
        float ks = (kmax > 0.0f) ? (kmax / 127.0f) : 1.0f;
        float vs = (vmax > 0.0f) ? (vmax / 127.0f) : 1.0f;
        float iks = (kmax > 0.0f) ? (127.0f / kmax) : 0.0f;
        float ivs = (vmax > 0.0f) ? (127.0f / vmax) : 0.0f;
        if (lane == 0u) {
            k_scales[ulong(slot) * p.nk + kh] = half(ks);
            v_scales[ulong(slot) * p.nk + kh] = half(vs);
        }
        device char *kd = reinterpret_cast<device char *>(k_cache) + dst_off;
        device char *vd = reinterpret_cast<device char *>(v_cache) + dst_off;
        for (uint e = 0u; e < elems; ++e) {
            uint d = e * 32u + lane;
            if (d < p.head_dim) {
                kd[d] = char(rint(clamp(kv[e] * iks, -127.0f, 127.0f)));
                vd[d] = char(rint(clamp(vv[e] * ivs, -127.0f, 127.0f)));
            }
        }
    }
}

// Fused decode (count == 1) K/V static OR dynamic k=4 ShortConv + rolling state update
// + K L2-clip + V unweighted RMSNorm + FP16/INT8 KV cache write in ONE single kernel for count = 1..16 (linear & tree)!
// Eliminates 96 ShortConv/DynShortConv dispatches, 48 GPU barriers, and intermediate attn_k_conv/attn_v_conv DRAM traffic.
kernel void ops_kv_conv_write(device const float *k_in [[buffer(0)]],
                              device const float *v_in [[buffer(1)]],
                              device uchar *k_cache [[buffer(2)]],
                              device uchar *v_cache [[buffer(3)]],
                              device half *k_scales [[buffer(4)]],
                              device half *v_scales [[buffer(5)]],
                              device const float *k_w [[buffer(6)]],
                              device const float *v_w [[buffer(7)]],
                              device float *k_state [[buffer(8)]],
                              device float *v_state [[buffer(9)]],
                              device const float *dyn_kw [[buffer(10)]],
                              device const float *dyn_vw [[buffer(11)]],
                              constant OpsAttnParams &p [[buffer(12)]],
                              device float *k_hist [[buffer(13)]],
                              device float *v_hist [[buffer(14)]],
                              constant OpsTreeMeta &tm [[buffer(15)]],
                              uint2 tgid [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_k[16 * 128];
    threadgroup float tg_v[16 * 128];
    uint kh = tgid.x;
    if (kh >= p.nk || p.count == 0u || p.count > 16u || p.head_dim > 256u) return;
    bool tree = (tm.tree_mode != 0u);
    if (tree && p.head_dim > 128u) return;
    uint ch = p.nk * p.head_dim;
    bool is_dyn = ((p.splits & 1u) != 0u);
    bool save_hist = (((p.splits >> 1) & 1u) != 0u);
    bool pow2_cap = (p.sliding > 0u) && ((p.kv_cap & (p.kv_cap - 1u)) == 0u);
    uint cap_mask = p.kv_cap - 1u;
    float inv_sc = is_dyn ? (1.0f / 3.0f) : 0.4472135955f;

    uint elems = (p.head_dim + 31u) / 32u;
    float ks0[8], ks1[8], ks2[8];
    float vs0[8], vs1[8], vs2[8];
    float kw0[8], kw1[8], kw2[8], kw3[8];
    float vw0[8], vw1[8], vw2[8], vw3[8];
    for (uint e = 0u; e < elems; ++e) {
        uint d = e * 32u + lane;
        if (d < p.head_dim) {
            uint c = kh * p.head_dim + d;
            ks0[e] = k_state[0u * ch + c]; ks1[e] = k_state[1u * ch + c]; ks2[e] = k_state[2u * ch + c];
            vs0[e] = v_state[0u * ch + c]; vs1[e] = v_state[1u * ch + c]; vs2[e] = v_state[2u * ch + c];
            if (save_hist) {
                k_hist[0u * ch + c] = ks0[e]; k_hist[1u * ch + c] = ks1[e]; k_hist[2u * ch + c] = ks2[e];
                v_hist[0u * ch + c] = vs0[e]; v_hist[1u * ch + c] = vs1[e]; v_hist[2u * ch + c] = vs2[e];
            }
            if (!is_dyn) {
                kw0[e] = k_w[ulong(c) * 4u + 0u]; kw1[e] = k_w[ulong(c) * 4u + 1u];
                kw2[e] = k_w[ulong(c) * 4u + 2u]; kw3[e] = k_w[ulong(c) * 4u + 3u];
                vw0[e] = v_w[ulong(c) * 4u + 0u]; vw1[e] = v_w[ulong(c) * 4u + 1u];
                vw2[e] = v_w[ulong(c) * 4u + 2u]; vw3[e] = v_w[ulong(c) * 4u + 3u];
            } else {
                kw0[e] = k_w[0u * ch + c]; kw1[e] = k_w[1u * ch + c];
                kw2[e] = k_w[2u * ch + c]; kw3[e] = k_w[3u * ch + c];
                vw0[e] = v_w[0u * ch + c]; vw1[e] = v_w[1u * ch + c];
                vw2[e] = v_w[2u * ch + c]; vw3[e] = v_w[3u * ch + c];
            }
        }
    }

    for (uint t = 0u; t < p.count; ++t) {
        uint pos = p.base_pos + t;
        uint slot = (p.sliding > 0u) ? (pow2_cap ? (pos & cap_mask) : (pos % p.kv_cap)) : pos;
        if (slot >= p.kv_cap) continue;
        ulong dst_off = (ulong(slot) * p.nk + kh) * p.head_dim;
        float dkw0 = 0.0f, dkw1 = 0.0f, dkw2 = 0.0f, dkw3 = 0.0f;
        float dvw0 = 0.0f, dvw1 = 0.0f, dvw2 = 0.0f, dvw3 = 0.0f;
        if (is_dyn) {
            ulong doff = (ulong(t) * p.nk + kh) * 4u;
            dkw0 = dyn_kw[doff + 0u]; dkw1 = dyn_kw[doff + 1u]; dkw2 = dyn_kw[doff + 2u]; dkw3 = dyn_kw[doff + 3u];
            dvw0 = dyn_vw[doff + 0u]; dvw1 = dyn_vw[doff + 1u]; dvw2 = dyn_vw[doff + 2u]; dvw3 = dyn_vw[doff + 3u];
        }
        int p1 = tree ? int(tm.parents[t]) : -1;
        int p2 = (tree && p1 >= 0) ? int(tm.parents[p1]) : -1;
        int p3 = (tree && p2 >= 0) ? int(tm.parents[p2]) : -1;

        float kv[8] = {};
        float vv[8] = {};
        float ksq = 0.0f, vsq = 0.0f;
        for (uint e = 0u; e < elems; ++e) {
            uint d = e * 32u + lane;
            if (d < p.head_dim) {
                uint c = kh * p.head_dim + d;
                ulong in_off = ulong(t) * ch + c;
                float xk = k_in[in_off];
                float xv = v_in[in_off];
                if (save_hist) {
                    k_hist[ulong(3u + t) * ch + c] = xk;
                    v_hist[ulong(3u + t) * ch + c] = xv;
                }
                float kt1, kt2, kt3, vt1, vt2, vt3;
                if (tree) {
                    tg_k[t * p.head_dim + d] = xk;
                    tg_v[t * p.head_dim + d] = xv;
                    kt1 = (p1 >= 0) ? tg_k[uint(p1) * p.head_dim + d] : ks2[e];
                    kt2 = (p2 >= 0) ? tg_k[uint(p2) * p.head_dim + d] : ((p1 >= 0) ? ks2[e] : ks1[e]);
                    kt3 = (p3 >= 0) ? tg_k[uint(p3) * p.head_dim + d] : ((p2 >= 0) ? ks2[e] : ((p1 >= 0) ? ks1[e] : ks0[e]));
                    vt1 = (p1 >= 0) ? tg_v[uint(p1) * p.head_dim + d] : vs2[e];
                    vt2 = (p2 >= 0) ? tg_v[uint(p2) * p.head_dim + d] : ((p1 >= 0) ? vs2[e] : vs1[e]);
                    vt3 = (p3 >= 0) ? tg_v[uint(p3) * p.head_dim + d] : ((p2 >= 0) ? vs2[e] : ((p1 >= 0) ? vs1[e] : vs0[e]));
                } else {
                    kt1 = ks2[e]; kt2 = ks1[e]; kt3 = ks0[e];
                    vt1 = vs2[e]; vt2 = vs1[e]; vt3 = vs0[e];
                    ks0[e] = ks1[e]; ks1[e] = ks2[e]; ks2[e] = xk;
                    vs0[e] = vs1[e]; vs1[e] = vs2[e]; vs2[e] = xv;
                }
                float fk, fv;
                if (!is_dyn) {
                    fk = (kw0[e] * kt3 + kw1[e] * kt2 + kw2[e] * kt1 + kw3[e] * xk + xk) * inv_sc;
                    fv = (vw0[e] * vt3 + vw1[e] * vt2 + vw2[e] * vt1 + vw3[e] * xv + xv) * inv_sc;
                } else {
                    fk = (xk * (kw0[e] + dkw0) + kt1 * (kw1[e] + dkw1)
                        + kt2 * (kw2[e] + dkw2) + kt3 * (kw3[e] + dkw3) + xk) * inv_sc;
                    fv = (xv * (vw0[e] + dvw0) + vt1 * (vw1[e] + dvw1)
                        + vt2 * (vw2[e] + dvw2) + vt3 * (vw3[e] + dvw3) + xv) * inv_sc;
                }
                kv[e] = fk;
                vv[e] = fv;
                if (p.k_clip_thresh > 0.0f) ksq += fk * fk;
                if (p.v_norm_eps > 0.0f) vsq += fv * fv;
            }
        }
        float k_mult = (p.k_clip_thresh > 0.0f) ? min(p.k_clip_thresh / (sqrt(simd_sum(ksq)) + 1e-6f), 1.0f) : 1.0f;
        float v_mult = (p.v_norm_eps > 0.0f) ? rsqrt(simd_sum(vsq) / float(p.head_dim) + p.v_norm_eps) : 1.0f;
        if (p.kv_int8 == 0u) {
            device half *kd = reinterpret_cast<device half *>(k_cache) + dst_off;
            device half *vd = reinterpret_cast<device half *>(v_cache) + dst_off;
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) {
                    kd[d] = half(clamp(kv[e] * k_mult, -65504.0f, 65504.0f));
                    vd[d] = half(clamp(vv[e] * v_mult, -65504.0f, 65504.0f));
                }
            }
        } else {
            float kmax = 0.0f, vmax = 0.0f;
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) {
                    kv[e] *= k_mult; vv[e] *= v_mult;
                    kmax = max(kmax, fabs(kv[e]));
                    vmax = max(vmax, fabs(vv[e]));
                }
            }
            kmax = simd_max(kmax);
            vmax = simd_max(vmax);
            float ks = (kmax > 0.0f) ? (kmax / 127.0f) : 1.0f;
            float vs = (vmax > 0.0f) ? (vmax / 127.0f) : 1.0f;
            float iks = (kmax > 0.0f) ? (127.0f / kmax) : 0.0f;
            float ivs = (vmax > 0.0f) ? (127.0f / vmax) : 0.0f;
            if (lane == 0u) {
                k_scales[ulong(slot) * p.nk + kh] = half(ks);
                v_scales[ulong(slot) * p.nk + kh] = half(vs);
            }
            device char *kd = reinterpret_cast<device char *>(k_cache) + dst_off;
            device char *vd = reinterpret_cast<device char *>(v_cache) + dst_off;
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) {
                    kd[d] = char(rint(clamp(kv[e] * iks, -127.0f, 127.0f)));
                    vd[d] = char(rint(clamp(vv[e] * ivs, -127.0f, 127.0f)));
                }
            }
        }
    }
    if (!tree) {
        for (uint e = 0u; e < elems; ++e) {
            uint d = e * 32u + lane;
            if (d < p.head_dim) {
                uint c = kh * p.head_dim + d;
                k_state[0u * ch + c] = ks0[e]; k_state[1u * ch + c] = ks1[e]; k_state[2u * ch + c] = ks2[e];
                v_state[0u * ch + c] = vs0[e]; v_state[1u * ch + c] = vs1[e]; v_state[2u * ch + c] = vs2[e];
            }
        }
    }
}

// Single-pass online FlashAttention (GQA-grouped when gqa <= 8 so sibling query heads share L1 KV!).
// Zero-spill pure-register float4 fast path for head_dim <= 128 (head_dim % 4 == 0); scalar fallback up to 256.
kernel void ops_attn_flash(device const float *q_buf [[buffer(0)]],
                           device const uchar *k_cache [[buffer(1)]],
                           device const uchar *v_cache [[buffer(2)]],
                           device const half *k_scales [[buffer(3)]],
                           device const half *v_scales [[buffer(4)]],
                           device const float *rel_q [[buffer(5)]],
                           device const float *rel_proj [[buffer(6)]],
                           device const float *sinks [[buffer(7)]],
                           device const float *gate [[buffer(8)]],
                           device float *out [[buffer(9)]],
                           constant OpsAttnParams &p [[buffer(10)]],
                           uint2 tgid [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    uint t = tgid.y;
    uint gqa = p.nq / p.nk;
    bool grouped = (gqa <= 8u && (p.nq % p.nk) == 0u);
    uint kh = grouped ? tgid.x : (tgid.x / gqa);
    uint h  = grouped ? (kh * gqa + sg) : tgid.x;
    if (h >= p.nq || kh >= p.nk || t >= p.count) return;
    uint qpos = p.base_pos + t;
    bool use_sink = (p.has_sink & 1u) != 0u;
    bool bidir = (p.has_sink & 2u) != 0u;
    uint k_start = bidir
        ? ((p.sliding > 0u && p.base_pos > p.sliding) ? (p.base_pos - p.sliding) : 0u)
        : ((p.sliding > 0u && qpos + 1u > p.sliding) ? (qpos + 1u - p.sliding) : 0u);
    uint k_end = bidir ? (p.base_pos + p.count) : (qpos + 1u);

    float rq_lane = 0.0f;
    if (p.d_rel > 0u && lane < p.d_rel) {
        rq_lane = rel_q[(ulong(t) * p.nq + h) * p.d_rel + lane];
    }
    float m_val = -1e30f;
    float l_val = 0.0f;
    if (use_sink) {
        m_val = sinks[ulong(t) * p.nq + h];
        l_val = 1.0f;
    }

    if ((p.head_dim & 3u) == 0u && p.head_dim <= 128u) {
        uint hd4 = p.head_dim >> 2;
        device const float4 *q4 = reinterpret_cast<device const float4 *>(q_buf);
        ulong qoff4 = (ulong(t) * p.nq + h) * hd4;
        float4 qv = (lane < hd4) ? (q4[qoff4 + lane] * p.scale) : float4(0.0f);
        float4 acc = float4(0.0f);
        device const half4 *kh4 = reinterpret_cast<device const half4 *>(k_cache);
        device const half4 *vh4 = reinterpret_cast<device const half4 *>(v_cache);
        device const char4 *ki4 = reinterpret_cast<device const char4 *>(k_cache);
        device const char4 *vi4 = reinterpret_cast<device const char4 *>(v_cache);
        for (uint kp = k_start; kp < k_end; ++kp) {
            uint slot = (p.sliding > 0u) ? (kp % p.kv_cap) : kp;
            ulong koff4 = (ulong(slot) * p.nk + kh) * hd4;
            float dot_qk = 0.0f;
            float vs_val = 1.0f;
            if (p.kv_int8 == 0u) {
                if (lane < hd4) dot_qk = dot(qv, float4(kh4[koff4 + lane]));
            } else {
                float ks = float(k_scales[ulong(slot) * p.nk + kh]);
                vs_val = float(v_scales[ulong(slot) * p.nk + kh]);
                if (lane < hd4) dot_qk = dot(qv, float4(ki4[koff4 + lane])) * ks;
            }
            float score = simd_sum(dot_qk);
            uint dist = qpos - kp;
            if (p.d_rel > 0u && dist < p.rel_extent) {
                bool rel_t = (p.has_sink & 4u) != 0u;
                float rpv = rel_t ? rel_proj[ulong(dist) * p.d_rel + lane]
                                  : rel_proj[ulong(lane) * p.rel_extent + dist];
                float rb = (lane < p.d_rel) ? (rq_lane * rpv) : 0.0f;
                score += simd_sum(rb);
            }
            float m_new = max(m_val, score);
            float alpha = exp(m_val - m_new);
            float beta = exp(score - m_new);
            l_val = l_val * alpha + beta;
            float wv = beta * vs_val;
            if (lane < hd4) {
                float4 vv = (p.kv_int8 == 0u) ? float4(vh4[koff4 + lane]) : float4(vi4[koff4 + lane]);
                acc = acc * alpha + vv * wv;
            }
            m_val = m_new;
        }
        if (lane < hd4) {
            float4 res = acc * ((l_val > 0.0f) ? (1.0f / l_val) : 0.0f);
            if (p.has_gate != 0u) {
                device const float4 *gate4 = reinterpret_cast<device const float4 *>(gate);
                res /= (float4(1.0f) + exp(-gate4[qoff4 + lane]));
            }
            reinterpret_cast<device float4 *>(out)[qoff4 + lane] = res;
        }
        return;
    }

    ulong qoff = (ulong(t) * p.nq + h) * p.head_dim;
    float qv[8] = {};
    float acc[8] = {};
    uint elems = (p.head_dim + 31u) / 32u;
    for (uint e = 0u; e < elems; ++e) {
        uint d = e * 32u + lane;
        if (d < p.head_dim) qv[e] = q_buf[qoff + d] * p.scale;
    }

    device const half *kh_base = reinterpret_cast<device const half *>(k_cache);
    device const half *vh_base = reinterpret_cast<device const half *>(v_cache);
    device const char *ki_base = reinterpret_cast<device const char *>(k_cache);
    device const char *vi_base = reinterpret_cast<device const char *>(v_cache);

    for (uint kp = k_start; kp < k_end; ++kp) {
        uint slot = (p.sliding > 0u) ? (kp % p.kv_cap) : kp;
        ulong koff = (ulong(slot) * p.nk + kh) * p.head_dim;
        float dot_qk = 0.0f;
        float vs_val = 1.0f;
        if (p.kv_int8 == 0u) {
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) dot_qk += qv[e] * float(kh_base[koff + d]);
            }
        } else {
            float ks = float(k_scales[ulong(slot) * p.nk + kh]);
            vs_val = float(v_scales[ulong(slot) * p.nk + kh]);
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) dot_qk += qv[e] * float(ki_base[koff + d]);
            }
            dot_qk *= ks;
        }
        float score = simd_sum(dot_qk);

        uint dist = qpos - kp;
        if (p.d_rel > 0u && dist < p.rel_extent) {
            bool rel_t = (p.has_sink & 4u) != 0u;
            float rpv = rel_t ? rel_proj[ulong(dist) * p.d_rel + lane]
                              : rel_proj[ulong(lane) * p.rel_extent + dist];
            float rb = (lane < p.d_rel) ? (rq_lane * rpv) : 0.0f;
            score += simd_sum(rb);
        }

        float m_new = max(m_val, score);
        float alpha = exp(m_val - m_new);
        float beta = exp(score - m_new);
        l_val = l_val * alpha + beta;
        float wv = beta * vs_val;
        if (p.kv_int8 == 0u) {
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) acc[e] = acc[e] * alpha + wv * float(vh_base[koff + d]);
            }
        } else {
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) acc[e] = acc[e] * alpha + wv * float(vi_base[koff + d]);
            }
        }
        m_val = m_new;
    }

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    for (uint e = 0u; e < elems; ++e) {
        uint d = e * 32u + lane;
        if (d < p.head_dim) {
            float v = acc[e] * inv_l;
            if (p.has_gate != 0u) {
                float g = gate[qoff + d];
                v /= (1.0f + exp(-g));
            }
            out[qoff + d] = v;
        }
    }
}

// Tiled FlashAttention for prefill (count >= 4, head_dim <= 128, head_dim % 4 == 0).
// 8 SIMDs (256 threads) per TG handle 16 flattened (t, h_local) queries sharing one KV head `kh`,
// cooperatively staging BK=32 K/V vectors into 16 KB threadgroup SRAM (16x less DRAM, 2x fewer barriers!).
kernel void ops_attn_flash_tiled(device const float *q_buf [[buffer(0)]],
                                 device const uchar *k_cache [[buffer(1)]],
                                 device const uchar *v_cache [[buffer(2)]],
                                 device const half *k_scales [[buffer(3)]],
                                 device const half *v_scales [[buffer(4)]],
                                 device const float *rel_q [[buffer(5)]],
                                 device const float *rel_proj [[buffer(6)]],
                                 device const float *sinks [[buffer(7)]],
                                 device const float *gate [[buffer(8)]],
                                 device float *out [[buffer(9)]],
                                 constant OpsAttnParams &p [[buffer(10)]],
                                 uint2 tgid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half shK[32 * 128];
    threadgroup half shV[32 * 128];
    uint kh = tgid.y;
    if (kh >= p.nk) return;
    uint gqa = p.nq / p.nk;
    uint total_q = p.count * gqa;
    uint tile_q0 = tgid.x * 16u;
    if (tile_q0 >= total_q) return;
    uint hd4 = p.head_dim >> 2;

    uint first_t = tile_q0 / gqa;
    uint last_q = min(tile_q0 + 15u, total_q - 1u);
    uint last_t = last_q / gqa;
    uint first_qpos = p.base_pos + first_t;
    bool use_sink = (p.has_sink & 1u) != 0u;
    bool bidir = (p.has_sink & 2u) != 0u;
    uint tile_k_lo = bidir
        ? ((p.sliding > 0u && p.base_pos > p.sliding) ? (p.base_pos - p.sliding) : 0u)
        : ((p.sliding > 0u && first_qpos + 1u > p.sliding) ? (first_qpos + 1u - p.sliding) : 0u);
    uint tile_k_hi = p.base_pos + (bidir ? p.count : (last_t + 1u));

    uint q0_flat = tile_q0 + sg * 2u;
    uint q1_flat = q0_flat + 1u;
    bool v0 = q0_flat < total_q;
    bool v1 = q1_flat < total_q;
    uint t0 = v0 ? (q0_flat / gqa) : 0u;
    uint h0 = v0 ? (kh * gqa + (q0_flat % gqa)) : 0u;
    uint t1 = v1 ? (q1_flat / gqa) : 0u;
    uint h1 = v1 ? (kh * gqa + (q1_flat % gqa)) : 0u;
    uint qpos0 = p.base_pos + t0;
    uint qpos1 = p.base_pos + t1;
    uint k_lo0 = bidir ? tile_k_lo : ((p.sliding > 0u && qpos0 + 1u > p.sliding) ? (qpos0 + 1u - p.sliding) : 0u);
    uint k_lo1 = bidir ? tile_k_lo : ((p.sliding > 0u && qpos1 + 1u > p.sliding) ? (qpos1 + 1u - p.sliding) : 0u);
    uint k_max0 = bidir ? (tile_k_hi - 1u) : qpos0;
    uint k_max1 = bidir ? (tile_k_hi - 1u) : qpos1;

    device const float4 *q4 = reinterpret_cast<device const float4 *>(q_buf);
    float4 qv0 = (v0 && lane < hd4) ? (q4[(ulong(t0) * p.nq + h0) * hd4 + lane] * p.scale) : float4(0.0f);
    float4 qv1 = (v1 && lane < hd4) ? (q4[(ulong(t1) * p.nq + h1) * hd4 + lane] * p.scale) : float4(0.0f);
    float rq0 = (v0 && p.d_rel > 0u && lane < p.d_rel) ? rel_q[(ulong(t0) * p.nq + h0) * p.d_rel + lane] : 0.0f;
    float rq1 = (v1 && p.d_rel > 0u && lane < p.d_rel) ? rel_q[(ulong(t1) * p.nq + h1) * p.d_rel + lane] : 0.0f;

    float m0 = (v0 && use_sink) ? sinks[ulong(t0) * p.nq + h0] : -1e30f;
    float l0 = (v0 && use_sink) ? 1.0f : 0.0f;
    float4 acc0 = float4(0.0f);

    float m1 = (v1 && use_sink) ? sinks[ulong(t1) * p.nq + h1] : -1e30f;
    float l1 = (v1 && use_sink) ? 1.0f : 0.0f;
    float4 acc1 = float4(0.0f);

    device const half4 *kh4 = reinterpret_cast<device const half4 *>(k_cache);
    device const half4 *vh4 = reinterpret_cast<device const half4 *>(v_cache);
    device const char4 *ki4 = reinterpret_cast<device const char4 *>(k_cache);
    device const char4 *vi4 = reinterpret_cast<device const char4 *>(v_cache);
    threadgroup half4 *shK4 = reinterpret_cast<threadgroup half4 *>(shK);
    threadgroup half4 *shV4 = reinterpret_cast<threadgroup half4 *>(shV);

    for (uint kb = tile_k_lo; kb < tile_k_hi; kb += 32u) {
        uint n_k = min(32u, tile_k_hi - kb);
        uint total_v = n_k * hd4;
        for (uint vi = tid; vi < total_v; vi += 256u) {
            uint j = vi / hd4;
            uint d4 = vi % hd4;
            uint kp = kb + j;
            uint slot = (p.sliding > 0u) ? (kp % p.kv_cap) : kp;
            ulong koff4 = (ulong(slot) * p.nk + kh) * hd4 + d4;
            if (p.kv_int8 == 0u) {
                shK4[j * hd4 + d4] = kh4[koff4];
                shV4[j * hd4 + d4] = vh4[koff4];
            } else {
                half ks = k_scales[ulong(slot) * p.nk + kh];
                half vs = v_scales[ulong(slot) * p.nk + kh];
                shK4[j * hd4 + d4] = half4(ki4[koff4]) * ks;
                shV4[j * hd4 + d4] = half4(vi4[koff4]) * vs;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0u; j < n_k; ++j) {
            uint kp = kb + j;
            float4 kv = (lane < hd4) ? float4(shK4[j * hd4 + lane]) : float4(0.0f);
            float4 vv = (lane < hd4) ? float4(shV4[j * hd4 + lane]) : float4(0.0f);
            if (v0 && kp >= k_lo0 && kp <= k_max0) {
                float sc = simd_sum(dot(qv0, kv));
                if (p.d_rel > 0u && kp <= qpos0) {
                    uint dist = qpos0 - kp;
                    if (dist < p.rel_extent) {
                        bool rel_t = (p.has_sink & 4u) != 0u;
                        float rpv = rel_t ? rel_proj[ulong(dist) * p.d_rel + lane]
                                          : rel_proj[ulong(lane) * p.rel_extent + dist];
                        float rb = (lane < p.d_rel) ? (rq0 * rpv) : 0.0f;
                        sc += simd_sum(rb);
                    }
                }
                float mn = max(m0, sc);
                float a = exp(m0 - mn);
                float b = exp(sc - mn);
                l0 = l0 * a + b;
                acc0 = acc0 * a + vv * b;
                m0 = mn;
            }
            if (v1 && kp >= k_lo1 && kp <= k_max1) {
                float sc = simd_sum(dot(qv1, kv));
                if (p.d_rel > 0u && kp <= qpos1) {
                    uint dist = qpos1 - kp;
                    if (dist < p.rel_extent) {
                        bool rel_t = (p.has_sink & 4u) != 0u;
                        float rpv = rel_t ? rel_proj[ulong(dist) * p.d_rel + lane]
                                          : rel_proj[ulong(lane) * p.rel_extent + dist];
                        float rb = (lane < p.d_rel) ? (rq1 * rpv) : 0.0f;
                        sc += simd_sum(rb);
                    }
                }
                float mn = max(m1, sc);
                float a = exp(m1 - mn);
                float b = exp(sc - mn);
                l1 = l1 * a + b;
                acc1 = acc1 * a + vv * b;
                m1 = mn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float4 *out4 = reinterpret_cast<device float4 *>(out);
    device const float4 *gate4 = reinterpret_cast<device const float4 *>(gate);
    if (v0 && lane < hd4) {
        ulong ooff4 = (ulong(t0) * p.nq + h0) * hd4 + lane;
        float4 res = acc0 * ((l0 > 0.0f) ? (1.0f / l0) : 0.0f);
        if (p.has_gate != 0u) {
            float4 g = gate4[ooff4];
            res /= (float4(1.0f) + exp(-g));
        }
        out4[ooff4] = res;
    }
    if (v1 && lane < hd4) {
        ulong ooff4 = (ulong(t1) * p.nq + h1) * hd4 + lane;
        float4 res = acc1 * ((l1 > 0.0f) ? (1.0f / l1) : 0.0f);
        if (p.has_gate != 0u) {
            float4 g = gate4[ooff4];
            res /= (float4(1.0f) + exp(-g));
        }
        out4[ooff4] = res;
    }
}

// Single-pass parallel-K decode FlashAttention (count <= 4, attend_len <= 1024, head_dim <= 128).
// Splits [k_lo, qpos+1) across NSG (4 or 8) SIMDs inside ONE TG and reduces in 4 KB SRAM:
// eliminates split_reduce launches, inter-kernel barriers, and part_ml/part_o DRAM writes!
kernel void ops_attn_flash_1pass(device const float *q_buf [[buffer(0)]],
                                 device const uchar *k_cache [[buffer(1)]],
                                 device const uchar *v_cache [[buffer(2)]],
                                 device const half *k_scales [[buffer(3)]],
                                 device const half *v_scales [[buffer(4)]],
                                 device const float *rel_q [[buffer(5)]],
                                 device const float *rel_proj [[buffer(6)]],
                                 device const float *sinks [[buffer(7)]],
                                 device const float *gate [[buffer(8)]],
                                 device float *out [[buffer(9)]],
                                 constant OpsAttnParams &p [[buffer(10)]],
                                 uint2 tgid [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float4 tg_o[8 * 32]; // 4 KB SRAM -> 4+ TGs/core!
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.nq || t >= p.count) return;
    uint gqa = p.nq / p.nk;
    uint kh = h / gqa;
    uint qpos = p.base_pos + t;
    bool use_sink = (p.has_sink & 1u) != 0u;
    bool bidir = (p.has_sink & 2u) != 0u;
    uint k_lo = bidir
        ? ((p.sliding > 0u && p.base_pos > p.sliding) ? (p.base_pos - p.sliding) : 0u)
        : ((p.sliding > 0u && qpos + 1u > p.sliding) ? (qpos + 1u - p.sliding) : 0u);
    uint k_hi = bidir ? (p.base_pos + p.count) : (qpos + 1u);
    uint total_k = k_hi - k_lo;
    uint chunk = (total_k + nsg - 1u) / nsg;
    uint k_start = k_lo + sg * chunk;
    uint k_end = min(k_hi, k_start + chunk);

    uint hd4 = p.head_dim >> 2;
    ulong qoff4 = (ulong(t) * p.nq + h) * hd4;
    float4 qv = (lane < hd4) ? (reinterpret_cast<device const float4 *>(q_buf)[qoff4 + lane] * p.scale) : float4(0.0f);
    float rq_lane = (p.d_rel > 0u && lane < p.d_rel) ? rel_q[(ulong(t) * p.nq + h) * p.d_rel + lane] : 0.0f;

    float4 acc = float4(0.0f);
    float m_val = -1e30f;
    float l_val = 0.0f;
    if (k_start < k_end) {
        device const half4 *kh4 = reinterpret_cast<device const half4 *>(k_cache);
        device const half4 *vh4 = reinterpret_cast<device const half4 *>(v_cache);
        device const char4 *ki4 = reinterpret_cast<device const char4 *>(k_cache);
        device const char4 *vi4 = reinterpret_cast<device const char4 *>(v_cache);
        bool pow2_cap = (p.sliding > 0u) && ((p.kv_cap & (p.kv_cap - 1u)) == 0u);
        uint cap_mask = p.kv_cap - 1u;
        for (uint kp = k_start; kp < k_end; ++kp) {
            uint slot = (p.sliding > 0u) ? (pow2_cap ? (kp & cap_mask) : (kp % p.kv_cap)) : kp;
            ulong koff4 = (ulong(slot) * p.nk + kh) * hd4;
            float dot_qk = 0.0f;
            float vs_val = 1.0f;
            if (p.kv_int8 == 0u) {
                if (lane < hd4) dot_qk = dot(qv, float4(kh4[koff4 + lane]));
            } else {
                float ks = float(k_scales[ulong(slot) * p.nk + kh]);
                vs_val = float(v_scales[ulong(slot) * p.nk + kh]);
                if (lane < hd4) dot_qk = dot(qv, float4(ki4[koff4 + lane])) * ks;
            }
            float score = simd_sum(dot_qk);
            uint dist = qpos - kp;
            if (p.d_rel > 0u && dist < p.rel_extent) {
                bool rel_t = (p.has_sink & 4u) != 0u;
                float rpv = rel_t ? rel_proj[ulong(dist) * p.d_rel + lane]
                                  : rel_proj[ulong(lane) * p.rel_extent + dist];
                float rb = (lane < p.d_rel) ? (rq_lane * rpv) : 0.0f;
                score += simd_sum(rb);
            }
            float m_new = max(m_val, score);
            float alpha = exp(m_val - m_new);
            float beta = exp(score - m_new);
            l_val = l_val * alpha + beta;
            float wv = beta * vs_val;
            if (lane < hd4) {
                float4 vv = (p.kv_int8 == 0u) ? float4(vh4[koff4 + lane]) : float4(vi4[koff4 + lane]);
                acc = acc * alpha + vv * wv;
            }
            m_val = m_new;
        }
    }
    if (lane == 0u) {
        tg_m[sg] = m_val;
        tg_l[sg] = l_val;
    }
    if (lane < hd4) tg_o[sg * 32u + lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        threadgroup float ws[8];
        float sink_v = use_sink ? sinks[ulong(t) * p.nq + h] : -1e30f;
        float lm = (lane < nsg && tg_l[lane] > 0.0f) ? tg_m[lane] : -1e30f;
        float ll = (lane < nsg) ? tg_l[lane] : 0.0f;
        float m_max = max(sink_v, simd_max(lm));
        float w = (lane < nsg && ll > 0.0f) ? exp(lm - m_max) : 0.0f;
        if (lane < 8u) ws[lane] = w;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float l_tot = simd_sum(ll * w) + (use_sink ? exp(sink_v - m_max) : 0.0f);
        float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        if (lane < hd4) {
            float4 tot = float4(0.0f);
            for (uint s = 0u; s < nsg; ++s) {
                float wv = ws[s];
                if (wv > 0.0f) tot += tg_o[s * 32u + lane] * wv;
            }
            float4 res = tot * inv_l;
            if (p.has_gate != 0u) {
                float4 g = reinterpret_cast<device const float4 *>(gate)[qoff4 + lane];
                res /= (float4(1.0f) + exp(-g));
            }
            reinterpret_cast<device float4 *>(out)[qoff4 + lane] = res;
        }
    }
}

// Split-K FlashDecode partition kernel for long contexts (M <= 8, attend_len > 128).
// GQA-grouped when gqa <= 8: all `gqa` query heads sharing KV head `kh` co-reside in
// one TG on the same GPU core (3x-8x less L2/DRAM KV traffic!) with vectorized half4/char4 loads.
kernel void ops_attn_split_decode(device const float *q_buf [[buffer(0)]],
                                  device const uchar *k_cache [[buffer(1)]],
                                  device const uchar *v_cache [[buffer(2)]],
                                  device const half *k_scales [[buffer(3)]],
                                  device const half *v_scales [[buffer(4)]],
                                  device const float *rel_q [[buffer(5)]],
                                  device const float *rel_proj [[buffer(6)]],
                                  device float2 *part_ml [[buffer(7)]],
                                  device float *part_o [[buffer(8)]],
                                  constant OpsAttnParams &p [[buffer(9)]],
                                  uint3 tgid [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    uint s = tgid.x;
    uint t = tgid.z;
    uint gqa = p.nq / p.nk;
    bool grouped = (gqa <= 8u && (p.nq % p.nk) == 0u);
    uint kh = grouped ? tgid.y : (tgid.y / gqa);
    uint h  = grouped ? (kh * gqa + sg) : tgid.y;
    if (s >= p.splits || h >= p.nq || kh >= p.nk || t >= p.count) return;
    uint qpos = p.base_pos + t;
    bool bidir = (p.has_sink & 2u) != 0u;
    uint k_lo = bidir
        ? ((p.sliding > 0u && p.base_pos > p.sliding) ? (p.base_pos - p.sliding) : 0u)
        : ((p.sliding > 0u && qpos + 1u > p.sliding) ? (qpos + 1u - p.sliding) : 0u);
    uint k_hi = bidir ? (p.base_pos + p.count) : (qpos + 1u);
    uint total_k = k_hi - k_lo;
    uint chunk = (total_k + p.splits - 1u) / p.splits;
    uint k_start = k_lo + s * chunk;
    uint k_end = min(k_hi, k_start + chunk);

    ulong pidx = (ulong(t) * p.nq + h) * p.splits + s;
    ulong po_off = pidx * p.head_dim;
    if (k_start >= k_end) {
        if (lane == 0u) part_ml[pidx] = float2(-1e30f, 0.0f);
        for (uint d = lane; d < p.head_dim; d += 32u) part_o[po_off + d] = 0.0f;
        return;
    }

    float rq_lane = 0.0f;
    if (p.d_rel > 0u && lane < p.d_rel) {
        rq_lane = rel_q[(ulong(t) * p.nq + h) * p.d_rel + lane];
    }

    if ((p.head_dim & 3u) == 0u && p.head_dim <= 128u) {
        uint hd4 = p.head_dim >> 2;
        device const float4 *q4 = reinterpret_cast<device const float4 *>(q_buf);
        ulong qoff4 = (ulong(t) * p.nq + h) * hd4;
        float4 qv = (lane < hd4) ? (q4[qoff4 + lane] * p.scale) : float4(0.0f);
        float4 acc = float4(0.0f);
        float m_val = -1e30f;
        float l_val = 0.0f;
        device const half4 *kh4 = reinterpret_cast<device const half4 *>(k_cache);
        device const half4 *vh4 = reinterpret_cast<device const half4 *>(v_cache);
        device const char4 *ki4 = reinterpret_cast<device const char4 *>(k_cache);
        device const char4 *vi4 = reinterpret_cast<device const char4 *>(v_cache);
        bool pow2_cap = (p.sliding > 0u) && ((p.kv_cap & (p.kv_cap - 1u)) == 0u);
        uint cap_mask = p.kv_cap - 1u;
        for (uint kp = k_start; kp < k_end; ++kp) {
            uint slot = (p.sliding > 0u) ? (pow2_cap ? (kp & cap_mask) : (kp % p.kv_cap)) : kp;
            ulong koff4 = (ulong(slot) * p.nk + kh) * hd4;
            float dot_qk = 0.0f;
            float vs_val = 1.0f;
            if (p.kv_int8 == 0u) {
                if (lane < hd4) dot_qk = dot(qv, float4(kh4[koff4 + lane]));
            } else {
                float ks = float(k_scales[ulong(slot) * p.nk + kh]);
                vs_val = float(v_scales[ulong(slot) * p.nk + kh]);
                if (lane < hd4) dot_qk = dot(qv, float4(ki4[koff4 + lane])) * ks;
            }
            float score = simd_sum(dot_qk);
            uint dist = qpos - kp;
            if (p.d_rel > 0u && dist < p.rel_extent) {
                bool rel_t = (p.has_sink & 4u) != 0u;
                float rpv = rel_t ? rel_proj[ulong(dist) * p.d_rel + lane]
                                  : rel_proj[ulong(lane) * p.rel_extent + dist];
                float rb = (lane < p.d_rel) ? (rq_lane * rpv) : 0.0f;
                score += simd_sum(rb);
            }
            float m_new = max(m_val, score);
            float alpha = exp(m_val - m_new);
            float beta = exp(score - m_new);
            l_val = l_val * alpha + beta;
            float wv = beta * vs_val;
            if (lane < hd4) {
                float4 vv = (p.kv_int8 == 0u) ? float4(vh4[koff4 + lane]) : float4(vi4[koff4 + lane]);
                acc = acc * alpha + vv * wv;
            }
            m_val = m_new;
        }
        if (lane == 0u) part_ml[pidx] = float2(m_val, l_val);
        if (lane < hd4) reinterpret_cast<device float4 *>(part_o)[pidx * hd4 + lane] = acc;
        return;
    }

    if ((p.head_dim & 3u) == 0u && p.head_dim <= 256u) {
        uint hd4 = p.head_dim >> 2;
        uint elems4 = (hd4 + 31u) / 32u;
        device const float4 *q4 = reinterpret_cast<device const float4 *>(q_buf);
        ulong qoff4 = (ulong(t) * p.nq + h) * hd4;
        float4 qv[2] = {float4(0.0f), float4(0.0f)};
        float4 acc[2] = {float4(0.0f), float4(0.0f)};
        for (uint e = 0u; e < elems4; ++e) {
            uint d4 = e * 32u + lane;
            if (d4 < hd4) qv[e] = q4[qoff4 + d4] * p.scale;
        }
        float m_val = -1e30f;
        float l_val = 0.0f;
        device const half4 *kh4 = reinterpret_cast<device const half4 *>(k_cache);
        device const half4 *vh4 = reinterpret_cast<device const half4 *>(v_cache);
        device const char4 *ki4 = reinterpret_cast<device const char4 *>(k_cache);
        device const char4 *vi4 = reinterpret_cast<device const char4 *>(v_cache);
        for (uint kp = k_start; kp < k_end; ++kp) {
            uint slot = (p.sliding > 0u) ? (kp % p.kv_cap) : kp;
            ulong koff4 = (ulong(slot) * p.nk + kh) * hd4;
            float dot_qk = 0.0f;
            float vs_val = 1.0f;
            if (p.kv_int8 == 0u) {
                for (uint e = 0u; e < elems4; ++e) {
                    uint d4 = e * 32u + lane;
                    if (d4 < hd4) dot_qk += dot(qv[e], float4(kh4[koff4 + d4]));
                }
            } else {
                float ks = float(k_scales[ulong(slot) * p.nk + kh]);
                vs_val = float(v_scales[ulong(slot) * p.nk + kh]);
                for (uint e = 0u; e < elems4; ++e) {
                    uint d4 = e * 32u + lane;
                    if (d4 < hd4) dot_qk += dot(qv[e], float4(ki4[koff4 + d4]));
                }
                dot_qk *= ks;
            }
            float score = simd_sum(dot_qk);
            uint dist = qpos - kp;
            if (p.d_rel > 0u && dist < p.rel_extent) {
                bool rel_t = (p.has_sink & 4u) != 0u;
                float rpv = rel_t ? rel_proj[ulong(dist) * p.d_rel + lane]
                                  : rel_proj[ulong(lane) * p.rel_extent + dist];
                float rb = (lane < p.d_rel) ? (rq_lane * rpv) : 0.0f;
                score += simd_sum(rb);
            }
            float m_new = max(m_val, score);
            float alpha = exp(m_val - m_new);
            float beta = exp(score - m_new);
            l_val = l_val * alpha + beta;
            float wv = beta * vs_val;
            if (p.kv_int8 == 0u) {
                for (uint e = 0u; e < elems4; ++e) {
                    uint d4 = e * 32u + lane;
                    if (d4 < hd4) acc[e] = acc[e] * alpha + float4(vh4[koff4 + d4]) * wv;
                }
            } else {
                for (uint e = 0u; e < elems4; ++e) {
                    uint d4 = e * 32u + lane;
                    if (d4 < hd4) acc[e] = acc[e] * alpha + float4(vi4[koff4 + d4]) * wv;
                }
            }
            m_val = m_new;
        }
        if (lane == 0u) part_ml[pidx] = float2(m_val, l_val);
        device float4 *po4 = reinterpret_cast<device float4 *>(part_o);
        ulong po_off4 = pidx * hd4;
        for (uint e = 0u; e < elems4; ++e) {
            uint d4 = e * 32u + lane;
            if (d4 < hd4) po4[po_off4 + d4] = acc[e];
        }
        return;
    }

    ulong qoff = (ulong(t) * p.nq + h) * p.head_dim;
    float qv[8] = {};
    float acc[8] = {};
    uint elems = (p.head_dim + 31u) / 32u;
    for (uint e = 0u; e < elems; ++e) {
        uint d = e * 32u + lane;
        if (d < p.head_dim) qv[e] = q_buf[qoff + d] * p.scale;
    }
    float m_val = -1e30f;
    float l_val = 0.0f;
    device const half *kh_base = reinterpret_cast<device const half *>(k_cache);
    device const half *vh_base = reinterpret_cast<device const half *>(v_cache);
    device const char *ki_base = reinterpret_cast<device const char *>(k_cache);
    device const char *vi_base = reinterpret_cast<device const char *>(v_cache);

    for (uint kp = k_start; kp < k_end; ++kp) {
        uint slot = (p.sliding > 0u) ? (kp % p.kv_cap) : kp;
        ulong koff = (ulong(slot) * p.nk + kh) * p.head_dim;
        float dot_qk = 0.0f;
        float vs_val = 1.0f;
        if (p.kv_int8 == 0u) {
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) dot_qk += qv[e] * float(kh_base[koff + d]);
            }
        } else {
            float ks = float(k_scales[ulong(slot) * p.nk + kh]);
            vs_val = float(v_scales[ulong(slot) * p.nk + kh]);
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) dot_qk += qv[e] * float(ki_base[koff + d]);
            }
            dot_qk *= ks;
        }
        float score = simd_sum(dot_qk);
        uint dist = qpos - kp;
        if (p.d_rel > 0u && dist < p.rel_extent) {
            bool rel_t = (p.has_sink & 4u) != 0u;
            float rpv = rel_t ? rel_proj[ulong(dist) * p.d_rel + lane]
                              : rel_proj[ulong(lane) * p.rel_extent + dist];
            float rb = (lane < p.d_rel) ? (rq_lane * rpv) : 0.0f;
            score += simd_sum(rb);
        }
        float m_new = max(m_val, score);
        float alpha = exp(m_val - m_new);
        float beta = exp(score - m_new);
        l_val = l_val * alpha + beta;
        float wv = beta * vs_val;
        if (p.kv_int8 == 0u) {
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) acc[e] = acc[e] * alpha + wv * float(vh_base[koff + d]);
            }
        } else {
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) acc[e] = acc[e] * alpha + wv * float(vi_base[koff + d]);
            }
        }
        m_val = m_new;
    }

    if (lane == 0u) part_ml[pidx] = float2(m_val, l_val);
    for (uint e = 0u; e < elems; ++e) {
        uint d = e * 32u + lane;
        if (d < p.head_dim) part_o[po_off + d] = acc[e];
    }
}

// Deterministic aligned KV block bounds shared by ops_attn_split_batch & ops.inc.
// Every KV position `kp` maps to the exact same block index regardless of count (1..16) or tree shape,
// guaranteeing 100% bit-exact FP32 attention parity across ordinary decode, linear verify, and tree verify!
// Global layers use 256-key blocks through 8K (4x parallelism at 4K) and 512-key blocks through 32K (2x at 16K).
static inline void ops_det_kv_block(uint s, uint k_base_blk, uint sliding, thread uint &lo, thread uint &hi) {
    if (sliding > 0u) {
        lo = (k_base_blk + s) << 7;
        hi = lo + 128u;
    } else if (s < 4u) {
        lo = s << 6;
        hi = lo + 64u;
    } else if (s < 35u) {
        lo = 256u + ((s - 4u) << 8);
        hi = lo + 256u;
    } else if (s < 83u) {
        lo = 8192u + ((s - 35u) << 9);
        hi = lo + 512u;
    } else {
        lo = 32768u + ((s - 83u) << 10);
        hi = lo + 1024u;
    }
}

// Shared-KV Deterministic Batched Split-K FlashAttention (count = 1..16, linear & tree!).
// Compile-time unrolled `QPS` (1 or 3 queries/SIMD) -> ZERO thread-local register stack spills!
// Coalesced 128-bit `uint4` SRAM tiling (10 KB total -> 3 TGs/core) + 4-key `exp2()` online softmax on
// query-invariant interior blocks (`kp + 20 <= qpos`) -> 100% bit-exact 0-ULP parity across count=1..16!
// Grid: (n_splits, nk, q_tiles), TG = nsg * 32.
// Encoding in p.splits: bits 0..15 = n_splits, bits 16..27 = k_base_blk, bits 28..31 = q_per_simd (1 or 3).
template<uint QPS>
static inline void ops_attn_split_batch_impl(device const float *q_buf,
                                             device const uchar *k_cache,
                                             device const uchar *v_cache,
                                             device const half *k_scales,
                                             device const half *v_scales,
                                             device const float *rel_q,
                                             device const float *rel_proj,
                                             device float2 *part_ml,
                                             device float *part_o,
                                             constant OpsAttnParams &p,
                                             constant OpsTreeMeta &tm,
                                             device const float *sinks,
                                             device const float *gate,
                                             device float *out,
                                             device half *out_h,
                                             threadgroup uint4 *tg_k,
                                             threadgroup uint4 *tg_v,
                                             threadgroup float4 *tg_rp,
                                             threadgroup float *tg_ks,
                                             threadgroup float *tg_vs,
                                             uint3 tgid, uint lane, uint sg, uint nsg) {
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    uint n_splits = p.splits & 0xFFFFu;
    uint k_base_blk = (p.splits >> 16) & 0xFFFu;
    uint s = tgid.x;
    uint kh = tgid.y;
    uint qt = tgid.z;
    if (s >= n_splits || kh >= p.nk) return;

    uint gqa = p.nq / p.nk;
    uint total_q = p.count * gqa;
    uint hd4 = p.head_dim >> 2;
    bool tree = (tm.tree_mode != 0u);
    bool rel_t = (p.has_sink & 4u) != 0u;
    bool pow2_cap = (p.sliding > 0u) && ((p.kv_cap & (p.kv_cap - 1u)) == 0u);
    uint cap_mask = p.kv_cap - 1u;

    uint tid = sg * 32u + lane;
    uint nthreads = nsg * 32u;
    uint q_tile_stride = nsg * QPS;
    uint q_base = qt * q_tile_stride + sg * QPS;

    device const float4 *q4 = reinterpret_cast<device const float4 *>(q_buf);
    float q_scale = p.scale * kLog2E;
    float4 qv[QPS];
    float4 acc[QPS];
    float m_val[QPS];
    float l_val[QPS];
    float rq[QPS];
    uint qpos[QPS];
    uint klo[QPS];
    bool qact[QPS];

    uint min_klo = 0xFFFFFFFFu;
    uint max_klo = 0u;
    uint min_fast_end = 0xFFFFFFFFu;
    uint max_qpos = 0u;
    bool any_qact = false;
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < QPS; ++qi) {
        uint qf = q_base + qi;
        bool act = (qf < total_q);
        qact[qi] = act;
        any_qact = any_qact || act;
        acc[qi] = float4(0.0f);
        m_val[qi] = -INFINITY;
        l_val[qi] = 0.0f;
        if (act) {
            uint t = qf / gqa;
            uint h = kh * gqa + (qf % gqa);
            uint dep = (tree && t < 16u) ? uint(tm.depths[t]) : t;
            uint qp = p.base_pos + dep;
            uint kl = (p.sliding > 0u && qp + 1u > p.sliding) ? (qp + 1u - p.sliding) : 0u;
            uint fe = (qp >= 20u) ? ((qp - 16u) & ~3u) : 0u;
            qpos[qi] = qp;
            klo[qi] = kl;
            min_klo = min(min_klo, kl);
            max_klo = max(max_klo, kl);
            min_fast_end = min(min_fast_end, fe);
            max_qpos = max(max_qpos, qp);
            qv[qi] = (lane < hd4) ? (q4[(ulong(t) * p.nq + h) * hd4 + lane] * q_scale) : float4(0.0f);
            rq[qi] = (p.d_rel > 0u && lane < p.d_rel) ? (rel_q[(ulong(t) * p.nq + h) * p.d_rel + lane] * kLog2E) : 0.0f;
        } else {
            qpos[qi] = 0u; klo[qi] = 0u;
            qv[qi] = float4(0.0f); rq[qi] = 0.0f;
        }
    }

    uint b_lo = 0u, b_hi = 0u;
    ops_det_kv_block(s, k_base_blk, p.sliding, b_lo, b_hi);
    device const half4 *kh4 = reinterpret_cast<device const half4 *>(k_cache);
    device const half4 *vh4 = reinterpret_cast<device const half4 *>(v_cache);
    device const char4 *ki4 = reinterpret_cast<device const char4 *>(k_cache);
    device const char4 *vi4 = reinterpret_cast<device const char4 *>(v_cache);

    uint pref_end = min(b_hi, p.base_pos);
    if (p.head_dim == 128u && p.kv_int8 == 0u) {
        // Uniform TG-wide 16-key coalesced uint4 SRAM tile loop (all SIMDs participate in barriers!).
        uint base_klo = (p.sliding > 0u && p.base_pos + 1u > p.sliding) ? (p.base_pos + 1u - p.sliding) : 0u;
        uint tile_start = max(b_lo, base_klo & ~15u);
        uint max_qpos_all = p.base_pos + p.count - 1u;
        uint kv_u4_stride = p.nk * 16u;
        device const uint4 *ku4 = reinterpret_cast<device const uint4 *>(k_cache);
        device const uint4 *vu4 = reinterpret_cast<device const uint4 *>(v_cache);
        device const float4 *rp4 = reinterpret_cast<device const float4 *>(rel_proj);
        threadgroup const half4 *tk_h4 = reinterpret_cast<threadgroup const half4 *>(tg_k);
        threadgroup const half4 *tv_h4 = reinterpret_cast<threadgroup const half4 *>(tg_v);
        threadgroup const float *tg_rp_f = reinterpret_cast<threadgroup const float *>(tg_rp);

        for (uint tk = tile_start; tk < pref_end; tk += 16u) {
            uint n_tile = min(16u, pref_end - tk);
            uint n_u4 = n_tile * 16u;
            if (nthreads >= n_u4 * 2u) {
                if (tid < n_u4) {
                    uint j = tid >> 4;
                    uint c = tid & 15u;
                    uint kp = tk + j;
                    uint slot = (p.sliding > 0u) ? (pow2_cap ? (kp & cap_mask) : (kp % p.kv_cap)) : kp;
                    tg_k[tid] = ku4[ulong(slot) * kv_u4_stride + ulong(kh) * 16u + c];
                } else if (tid < n_u4 * 2u) {
                    uint idx = tid - n_u4;
                    uint j = idx >> 4;
                    uint c = idx & 15u;
                    uint kp = tk + j;
                    uint slot = (p.sliding > 0u) ? (pow2_cap ? (kp & cap_mask) : (kp % p.kv_cap)) : kp;
                    tg_v[idx] = vu4[ulong(slot) * kv_u4_stride + ulong(kh) * 16u + c];
                }
            } else {
                for (uint idx = tid; idx < n_u4; idx += nthreads) {
                    uint j = idx >> 4;
                    uint c = idx & 15u;
                    uint kp = tk + j;
                    uint slot = (p.sliding > 0u) ? (pow2_cap ? (kp & cap_mask) : (kp % p.kv_cap)) : kp;
                    ulong off_u4 = ulong(slot) * kv_u4_stride + ulong(kh) * 16u + c;
                    tg_k[idx] = ku4[off_u4];
                    tg_v[idx] = vu4[off_u4];
                }
            }
            uint d_lo = (p.base_pos >= tk + n_tile - 1u) ? (p.base_pos - (tk + n_tile - 1u)) : 0u;
            bool has_rel_tile = (p.d_rel > 0u && d_lo < p.rel_extent && max_qpos_all >= tk);
            bool stage_rp = false;
            if (has_rel_tile && rel_t && p.d_rel == 16u) {
                uint d_hi = min(p.rel_extent - 1u, max_qpos_all - tk);
                uint n_dist = (d_lo <= d_hi) ? (d_hi - d_lo + 1u) : 0u;
                if (n_dist > 0u && n_dist <= 32u) {
                    stage_rp = true;
                    uint n_v4 = n_dist * 4u;
                    for (uint idx = tid; idx < n_v4; idx += nthreads) {
                        uint di = idx >> 2;
                        uint c4 = idx & 3u;
                        tg_rp[idx] = rp4[ulong(d_lo + di) * 4ul + c4];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (any_qact) {
                uint j = 0u;
                for (; j + 3u < n_tile; j += 4u) {
                    uint kbase = tk + j;
                    if (kbase >= max_klo && kbase + 4u <= min_fast_end) {
                        float d0[QPS], d1[QPS], d2[QPS], d3[QPS];
                        {
                            float4 kv = float4(tk_h4[(j + 0u) * 32u + lane]);
                            #pragma clang loop unroll(full)
                            for (uint qi = 0u; qi < QPS; ++qi) d0[qi] = qact[qi] ? dot(qv[qi], kv) : 0.0f;
                        }
                        {
                            float4 kv = float4(tk_h4[(j + 1u) * 32u + lane]);
                            #pragma clang loop unroll(full)
                            for (uint qi = 0u; qi < QPS; ++qi) d1[qi] = qact[qi] ? dot(qv[qi], kv) : 0.0f;
                        }
                        {
                            float4 kv = float4(tk_h4[(j + 2u) * 32u + lane]);
                            #pragma clang loop unroll(full)
                            for (uint qi = 0u; qi < QPS; ++qi) d2[qi] = qact[qi] ? dot(qv[qi], kv) : 0.0f;
                        }
                        {
                            float4 kv = float4(tk_h4[(j + 3u) * 32u + lane]);
                            #pragma clang loop unroll(full)
                            for (uint qi = 0u; qi < QPS; ++qi) d3[qi] = qact[qi] ? dot(qv[qi], kv) : 0.0f;
                        }
                        float al[QPS];
                        #pragma clang loop unroll(full)
                        for (uint qi = 0u; qi < QPS; ++qi) {
                            if (qact[qi]) {
                                float r0 = d0[qi], r1 = d1[qi], r2 = d2[qi], r3 = d3[qi];
                                if (has_rel_tile && lane < p.d_rel) {
                                    uint dist0 = qpos[qi] - kbase;
                                    if (dist0 < p.rel_extent + 3u) {
                                        if (stage_rp) {
                                            if (dist0 < p.rel_extent)      r0 = fma(rq[qi], tg_rp_f[(dist0 - d_lo) * 16u + lane], r0);
                                            if (dist0 - 1u < p.rel_extent) r1 = fma(rq[qi], tg_rp_f[(dist0 - 1u - d_lo) * 16u + lane], r1);
                                            if (dist0 - 2u < p.rel_extent) r2 = fma(rq[qi], tg_rp_f[(dist0 - 2u - d_lo) * 16u + lane], r2);
                                            if (dist0 - 3u < p.rel_extent) r3 = fma(rq[qi], tg_rp_f[(dist0 - 3u - d_lo) * 16u + lane], r3);
                                        } else {
                                            if (dist0 < p.rel_extent)      r0 = fma(rq[qi], rel_t ? rel_proj[ulong(dist0) * p.d_rel + lane] : rel_proj[ulong(lane) * p.rel_extent + dist0], r0);
                                            if (dist0 - 1u < p.rel_extent) r1 = fma(rq[qi], rel_t ? rel_proj[ulong(dist0 - 1u) * p.d_rel + lane] : rel_proj[ulong(lane) * p.rel_extent + (dist0 - 1u)], r1);
                                            if (dist0 - 2u < p.rel_extent) r2 = fma(rq[qi], rel_t ? rel_proj[ulong(dist0 - 2u) * p.d_rel + lane] : rel_proj[ulong(lane) * p.rel_extent + (dist0 - 2u)], r2);
                                            if (dist0 - 3u < p.rel_extent) r3 = fma(rq[qi], rel_t ? rel_proj[ulong(dist0 - 3u) * p.d_rel + lane] : rel_proj[ulong(lane) * p.rel_extent + (dist0 - 3u)], r3);
                                        }
                                    }
                                }
                                float s0 = simd_sum(r0);
                                float s1 = simd_sum(r1);
                                float s2 = simd_sum(r2);
                                float s3 = simd_sum(r3);
                                float mt = max(max(s0, s1), max(s2, s3));
                                float mn = max(m_val[qi], mt);
                                float alpha = (m_val[qi] == -INFINITY) ? 0.0f : exp2(m_val[qi] - mn);
                                float w0 = exp2(s0 - mn), w1 = exp2(s1 - mn), w2 = exp2(s2 - mn), w3 = exp2(s3 - mn);
                                m_val[qi] = mn;
                                l_val[qi] = fma(l_val[qi], alpha, (w0 + w1) + (w2 + w3));
                                d0[qi] = w0; d1[qi] = w1; d2[qi] = w2; d3[qi] = w3; al[qi] = alpha;
                            } else {
                                d0[qi] = 0.0f; d1[qi] = 0.0f; d2[qi] = 0.0f; d3[qi] = 0.0f; al[qi] = 1.0f;
                            }
                        }
                        {
                            float4 vv = float4(tv_h4[(j + 0u) * 32u + lane]);
                            #pragma clang loop unroll(full)
                            for (uint qi = 0u; qi < QPS; ++qi) if (qact[qi]) acc[qi] = fma(d0[qi], vv, acc[qi] * al[qi]);
                        }
                        {
                            float4 vv = float4(tv_h4[(j + 1u) * 32u + lane]);
                            #pragma clang loop unroll(full)
                            for (uint qi = 0u; qi < QPS; ++qi) if (qact[qi]) acc[qi] = fma(d1[qi], vv, acc[qi]);
                        }
                        {
                            float4 vv = float4(tv_h4[(j + 2u) * 32u + lane]);
                            #pragma clang loop unroll(full)
                            for (uint qi = 0u; qi < QPS; ++qi) if (qact[qi]) acc[qi] = fma(d2[qi], vv, acc[qi]);
                        }
                        {
                            float4 vv = float4(tv_h4[(j + 3u) * 32u + lane]);
                            #pragma clang loop unroll(full)
                            for (uint qi = 0u; qi < QPS; ++qi) if (qact[qi]) acc[qi] = fma(d3[qi], vv, acc[qi]);
                        }
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint qi = 0u; qi < QPS; ++qi) {
                            if (!qact[qi]) continue;
                            uint qfe = (qpos[qi] >= 20u) ? ((qpos[qi] - 16u) & ~3u) : 0u;
                            if (kbase >= klo[qi] && kbase + 4u <= qfe) {
                                float d0 = dot(qv[qi], float4(tk_h4[(j + 0u) * 32u + lane]));
                                float d1 = dot(qv[qi], float4(tk_h4[(j + 1u) * 32u + lane]));
                                float d2 = dot(qv[qi], float4(tk_h4[(j + 2u) * 32u + lane]));
                                float d3 = dot(qv[qi], float4(tk_h4[(j + 3u) * 32u + lane]));
                                if (has_rel_tile && lane < p.d_rel) {
                                    uint dist0 = qpos[qi] - kbase;
                                    if (dist0 < p.rel_extent + 3u) {
                                        if (stage_rp) {
                                            if (dist0 < p.rel_extent)      d0 = fma(rq[qi], tg_rp_f[(dist0 - d_lo) * 16u + lane], d0);
                                            if (dist0 - 1u < p.rel_extent) d1 = fma(rq[qi], tg_rp_f[(dist0 - 1u - d_lo) * 16u + lane], d1);
                                            if (dist0 - 2u < p.rel_extent) d2 = fma(rq[qi], tg_rp_f[(dist0 - 2u - d_lo) * 16u + lane], d2);
                                            if (dist0 - 3u < p.rel_extent) d3 = fma(rq[qi], tg_rp_f[(dist0 - 3u - d_lo) * 16u + lane], d3);
                                        } else {
                                            if (dist0 < p.rel_extent)      d0 = fma(rq[qi], rel_t ? rel_proj[ulong(dist0) * p.d_rel + lane] : rel_proj[ulong(lane) * p.rel_extent + dist0], d0);
                                            if (dist0 - 1u < p.rel_extent) d1 = fma(rq[qi], rel_t ? rel_proj[ulong(dist0 - 1u) * p.d_rel + lane] : rel_proj[ulong(lane) * p.rel_extent + (dist0 - 1u)], d1);
                                            if (dist0 - 2u < p.rel_extent) d2 = fma(rq[qi], rel_t ? rel_proj[ulong(dist0 - 2u) * p.d_rel + lane] : rel_proj[ulong(lane) * p.rel_extent + (dist0 - 2u)], d2);
                                            if (dist0 - 3u < p.rel_extent) d3 = fma(rq[qi], rel_t ? rel_proj[ulong(dist0 - 3u) * p.d_rel + lane] : rel_proj[ulong(lane) * p.rel_extent + (dist0 - 3u)], d3);
                                        }
                                    }
                                }
                                float s0 = simd_sum(d0), s1 = simd_sum(d1), s2 = simd_sum(d2), s3 = simd_sum(d3);
                                float mt = max(max(s0, s1), max(s2, s3));
                                float mn = max(m_val[qi], mt);
                                float alpha = (m_val[qi] == -INFINITY) ? 0.0f : exp2(m_val[qi] - mn);
                                float w0 = exp2(s0 - mn), w1 = exp2(s1 - mn), w2 = exp2(s2 - mn), w3 = exp2(s3 - mn);
                                m_val[qi] = mn;
                                l_val[qi] = fma(l_val[qi], alpha, (w0 + w1) + (w2 + w3));
                                acc[qi] = fma(w0, float4(tv_h4[(j + 0u) * 32u + lane]), acc[qi] * alpha);
                                acc[qi] = fma(w1, float4(tv_h4[(j + 1u) * 32u + lane]), acc[qi]);
                                acc[qi] = fma(w2, float4(tv_h4[(j + 2u) * 32u + lane]), acc[qi]);
                                acc[qi] = fma(w3, float4(tv_h4[(j + 3u) * 32u + lane]), acc[qi]);
                            } else {
                                for (uint jj = 0u; jj < 4u; ++jj) {
                                    uint kp = kbase + jj;
                                    if (kp >= klo[qi]) {
                                        float4 kv = float4(tk_h4[(j + jj) * 32u + lane]);
                                        float4 vv = float4(tv_h4[(j + jj) * 32u + lane]);
                                        float dqk = dot(qv[qi], kv);
                                        if (has_rel_tile && lane < p.d_rel) {
                                            uint dist = qpos[qi] - kp;
                                            if (dist < p.rel_extent) {
                                                float rpv = stage_rp ? tg_rp_f[(dist - d_lo) * 16u + lane]
                                                                     : (rel_t ? rel_proj[ulong(dist) * p.d_rel + lane]
                                                                              : rel_proj[ulong(lane) * p.rel_extent + dist]);
                                                dqk = fma(rq[qi], rpv, dqk);
                                            }
                                        }
                                        float score = simd_sum(dqk);
                                        float mn = max(m_val[qi], score);
                                        float alpha = (m_val[qi] == -INFINITY) ? 0.0f : exp2(m_val[qi] - mn);
                                        float pw = exp2(score - mn);
                                        m_val[qi] = mn;
                                        l_val[qi] = fma(l_val[qi], alpha, pw);
                                        acc[qi] = fma(vv, pw, acc[qi] * alpha);
                                    }
                                }
                            }
                        }
                    }
                }
                for (; j < n_tile; ++j) {
                    uint kp = tk + j;
                    float4 kv = float4(tk_h4[j * 32u + lane]);
                    float4 vv = float4(tv_h4[j * 32u + lane]);
                    #pragma clang loop unroll(full)
                    for (uint qi = 0u; qi < QPS; ++qi) {
                        if (qact[qi] && kp >= klo[qi]) {
                            float dqk = dot(qv[qi], kv);
                            if (has_rel_tile && lane < p.d_rel) {
                                uint dist = qpos[qi] - kp;
                                if (dist < p.rel_extent) {
                                    float rpv = stage_rp ? tg_rp_f[(dist - d_lo) * 16u + lane]
                                                         : (rel_t ? rel_proj[ulong(dist) * p.d_rel + lane]
                                                                  : rel_proj[ulong(lane) * p.rel_extent + dist]);
                                    dqk = fma(rq[qi], rpv, dqk);
                                }
                            }
                            float score = simd_sum(dqk);
                            float mn = max(m_val[qi], score);
                            float alpha = (m_val[qi] == -INFINITY) ? 0.0f : exp2(m_val[qi] - mn);
                            float pw = exp2(score - mn);
                            m_val[qi] = mn;
                            l_val[qi] = fma(l_val[qi], alpha, pw);
                            acc[qi] = fma(vv, pw, acc[qi] * alpha);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (p.head_dim == 128u && p.kv_int8 != 0u) {
        // Uniform TG-wide 16-key coalesced uint4 SRAM tile loop for INT8 KV (half the DRAM reads of FP16!):
        // Matches scalar INT8 KV order bit-for-bit (0.000e0) across count = 1..=16!
        uint base_klo = (p.sliding > 0u && p.base_pos + 1u > p.sliding) ? (p.base_pos + 1u - p.sliding) : 0u;
        uint tile_start = max(b_lo, base_klo & ~15u);
        uint max_qpos_all = p.base_pos + p.count - 1u;
        uint kv_u4_stride = p.nk * 8u;
        device const uint4 *ku4 = reinterpret_cast<device const uint4 *>(k_cache);
        device const uint4 *vu4 = reinterpret_cast<device const uint4 *>(v_cache);
        device const float4 *rp4 = reinterpret_cast<device const float4 *>(rel_proj);
        threadgroup const char4 *tk_i4 = reinterpret_cast<threadgroup const char4 *>(tg_k);
        threadgroup const char4 *tv_i4 = reinterpret_cast<threadgroup const char4 *>(tg_v);
        threadgroup const float *tg_rp_f = reinterpret_cast<threadgroup const float *>(tg_rp);

        for (uint tk = tile_start; tk < pref_end; tk += 16u) {
            uint n_tile = min(16u, pref_end - tk);
            uint n_u4 = n_tile * 8u;
            if (nthreads >= n_u4 * 2u) {
                if (tid < n_u4) {
                    uint j = tid >> 3;
                    uint c = tid & 7u;
                    uint kp = tk + j;
                    uint slot = (p.sliding > 0u) ? (pow2_cap ? (kp & cap_mask) : (kp % p.kv_cap)) : kp;
                    tg_k[tid] = ku4[ulong(slot) * kv_u4_stride + ulong(kh) * 8u + c];
                } else if (tid < n_u4 * 2u) {
                    uint idx = tid - n_u4;
                    uint j = idx >> 3;
                    uint c = idx & 7u;
                    uint kp = tk + j;
                    uint slot = (p.sliding > 0u) ? (pow2_cap ? (kp & cap_mask) : (kp % p.kv_cap)) : kp;
                    tg_v[idx] = vu4[ulong(slot) * kv_u4_stride + ulong(kh) * 8u + c];
                }
            } else {
                for (uint idx = tid; idx < n_u4; idx += nthreads) {
                    uint j = idx >> 3;
                    uint c = idx & 7u;
                    uint kp = tk + j;
                    uint slot = (p.sliding > 0u) ? (pow2_cap ? (kp & cap_mask) : (kp % p.kv_cap)) : kp;
                    ulong off_u4 = ulong(slot) * kv_u4_stride + ulong(kh) * 8u + c;
                    tg_k[idx] = ku4[off_u4];
                    tg_v[idx] = vu4[off_u4];
                }
            }
            if (tid < n_tile) {
                uint kp = tk + tid;
                uint slot = (p.sliding > 0u) ? (pow2_cap ? (kp & cap_mask) : (kp % p.kv_cap)) : kp;
                ulong soff = ulong(slot) * p.nk + kh;
                tg_ks[tid] = float(k_scales[soff]);
                tg_vs[tid] = float(v_scales[soff]);
            }
            uint d_lo = (p.base_pos >= tk + n_tile - 1u) ? (p.base_pos - (tk + n_tile - 1u)) : 0u;
            bool has_rel_tile = (p.d_rel > 0u && d_lo < p.rel_extent && max_qpos_all >= tk);
            bool stage_rp = false;
            if (has_rel_tile && rel_t && p.d_rel == 16u) {
                uint d_hi = min(p.rel_extent - 1u, max_qpos_all - tk);
                uint n_dist = (d_lo <= d_hi) ? (d_hi - d_lo + 1u) : 0u;
                if (n_dist > 0u && n_dist <= 32u) {
                    stage_rp = true;
                    uint n_v4 = n_dist * 4u;
                    for (uint idx = tid; idx < n_v4; idx += nthreads) {
                        uint di = idx >> 2;
                        uint c4 = idx & 3u;
                        tg_rp[idx] = rp4[ulong(d_lo + di) * 4ul + c4];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (any_qact) {
                uint j = 0u;
                for (; j + 3u < n_tile; j += 4u) {
                    uint kbase = tk + j;
                    if (kbase >= max_klo && kbase + 4u <= min_fast_end) {
                        float d0[QPS], d1[QPS], d2[QPS], d3[QPS];
                        {
                            float4 kv = float4(tk_i4[(j + 0u) * 32u + lane]);
                            float ks = tg_ks[j + 0u];
                            #pragma clang loop unroll(full)
                            for (uint qi = 0u; qi < QPS; ++qi) d0[qi] = qact[qi] ? (dot(qv[qi], kv) * ks) : 0.0f;
                        }
                        {
                            float4 kv = float4(tk_i4[(j + 1u) * 32u + lane]);
                            float ks = tg_ks[j + 1u];
                            #pragma clang loop unroll(full)
                            for (uint qi = 0u; qi < QPS; ++qi) d1[qi] = qact[qi] ? (dot(qv[qi], kv) * ks) : 0.0f;
                        }
                        {
                            float4 kv = float4(tk_i4[(j + 2u) * 32u + lane]);
                            float ks = tg_ks[j + 2u];
                            #pragma clang loop unroll(full)
                            for (uint qi = 0u; qi < QPS; ++qi) d2[qi] = qact[qi] ? (dot(qv[qi], kv) * ks) : 0.0f;
                        }
                        {
                            float4 kv = float4(tk_i4[(j + 3u) * 32u + lane]);
                            float ks = tg_ks[j + 3u];
                            #pragma clang loop unroll(full)
                            for (uint qi = 0u; qi < QPS; ++qi) d3[qi] = qact[qi] ? (dot(qv[qi], kv) * ks) : 0.0f;
                        }
                        float al[QPS];
                        #pragma clang loop unroll(full)
                        for (uint qi = 0u; qi < QPS; ++qi) {
                            if (qact[qi]) {
                                float r0 = d0[qi], r1 = d1[qi], r2 = d2[qi], r3 = d3[qi];
                                if (has_rel_tile && lane < p.d_rel) {
                                    uint dist0 = qpos[qi] - kbase;
                                    if (dist0 < p.rel_extent + 3u) {
                                        if (stage_rp) {
                                            if (dist0 < p.rel_extent)      r0 = fma(rq[qi], tg_rp_f[(dist0 - d_lo) * 16u + lane], r0);
                                            if (dist0 - 1u < p.rel_extent) r1 = fma(rq[qi], tg_rp_f[(dist0 - 1u - d_lo) * 16u + lane], r1);
                                            if (dist0 - 2u < p.rel_extent) r2 = fma(rq[qi], tg_rp_f[(dist0 - 2u - d_lo) * 16u + lane], r2);
                                            if (dist0 - 3u < p.rel_extent) r3 = fma(rq[qi], tg_rp_f[(dist0 - 3u - d_lo) * 16u + lane], r3);
                                        } else {
                                            if (dist0 < p.rel_extent)      r0 = fma(rq[qi], rel_t ? rel_proj[ulong(dist0) * p.d_rel + lane] : rel_proj[ulong(lane) * p.rel_extent + dist0], r0);
                                            if (dist0 - 1u < p.rel_extent) r1 = fma(rq[qi], rel_t ? rel_proj[ulong(dist0 - 1u) * p.d_rel + lane] : rel_proj[ulong(lane) * p.rel_extent + (dist0 - 1u)], r1);
                                            if (dist0 - 2u < p.rel_extent) r2 = fma(rq[qi], rel_t ? rel_proj[ulong(dist0 - 2u) * p.d_rel + lane] : rel_proj[ulong(lane) * p.rel_extent + (dist0 - 2u)], r2);
                                            if (dist0 - 3u < p.rel_extent) r3 = fma(rq[qi], rel_t ? rel_proj[ulong(dist0 - 3u) * p.d_rel + lane] : rel_proj[ulong(lane) * p.rel_extent + (dist0 - 3u)], r3);
                                        }
                                    }
                                }
                                float s0 = simd_sum(r0);
                                float s1 = simd_sum(r1);
                                float s2 = simd_sum(r2);
                                float s3 = simd_sum(r3);
                                float mt = max(max(s0, s1), max(s2, s3));
                                float mn = max(m_val[qi], mt);
                                float alpha = (m_val[qi] == -INFINITY) ? 0.0f : exp2(m_val[qi] - mn);
                                float w0 = exp2(s0 - mn), w1 = exp2(s1 - mn), w2 = exp2(s2 - mn), w3 = exp2(s3 - mn);
                                m_val[qi] = mn;
                                l_val[qi] = fma(l_val[qi], alpha, (w0 + w1) + (w2 + w3));
                                d0[qi] = w0; d1[qi] = w1; d2[qi] = w2; d3[qi] = w3; al[qi] = alpha;
                            } else {
                                d0[qi] = 0.0f; d1[qi] = 0.0f; d2[qi] = 0.0f; d3[qi] = 0.0f; al[qi] = 1.0f;
                            }
                        }
                        {
                            float4 vv = float4(tv_i4[(j + 0u) * 32u + lane]);
                            float vs = tg_vs[j + 0u];
                            #pragma clang loop unroll(full)
                            for (uint qi = 0u; qi < QPS; ++qi) if (qact[qi]) acc[qi] = fma(d0[qi] * vs, vv, acc[qi] * al[qi]);
                        }
                        {
                            float4 vv = float4(tv_i4[(j + 1u) * 32u + lane]);
                            float vs = tg_vs[j + 1u];
                            #pragma clang loop unroll(full)
                            for (uint qi = 0u; qi < QPS; ++qi) if (qact[qi]) acc[qi] = fma(d1[qi] * vs, vv, acc[qi]);
                        }
                        {
                            float4 vv = float4(tv_i4[(j + 2u) * 32u + lane]);
                            float vs = tg_vs[j + 2u];
                            #pragma clang loop unroll(full)
                            for (uint qi = 0u; qi < QPS; ++qi) if (qact[qi]) acc[qi] = fma(d2[qi] * vs, vv, acc[qi]);
                        }
                        {
                            float4 vv = float4(tv_i4[(j + 3u) * 32u + lane]);
                            float vs = tg_vs[j + 3u];
                            #pragma clang loop unroll(full)
                            for (uint qi = 0u; qi < QPS; ++qi) if (qact[qi]) acc[qi] = fma(d3[qi] * vs, vv, acc[qi]);
                        }
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint qi = 0u; qi < QPS; ++qi) {
                            if (!qact[qi]) continue;
                            uint qfe = (qpos[qi] >= 20u) ? ((qpos[qi] - 16u) & ~3u) : 0u;
                            if (kbase >= klo[qi] && kbase + 4u <= qfe) {
                                float d0 = dot(qv[qi], float4(tk_i4[(j + 0u) * 32u + lane])) * tg_ks[j + 0u];
                                float d1 = dot(qv[qi], float4(tk_i4[(j + 1u) * 32u + lane])) * tg_ks[j + 1u];
                                float d2 = dot(qv[qi], float4(tk_i4[(j + 2u) * 32u + lane])) * tg_ks[j + 2u];
                                float d3 = dot(qv[qi], float4(tk_i4[(j + 3u) * 32u + lane])) * tg_ks[j + 3u];
                                if (has_rel_tile && lane < p.d_rel) {
                                    uint dist0 = qpos[qi] - kbase;
                                    if (dist0 < p.rel_extent + 3u) {
                                        if (stage_rp) {
                                            if (dist0 < p.rel_extent)      d0 = fma(rq[qi], tg_rp_f[(dist0 - d_lo) * 16u + lane], d0);
                                            if (dist0 - 1u < p.rel_extent) d1 = fma(rq[qi], tg_rp_f[(dist0 - 1u - d_lo) * 16u + lane], d1);
                                            if (dist0 - 2u < p.rel_extent) d2 = fma(rq[qi], tg_rp_f[(dist0 - 2u - d_lo) * 16u + lane], d2);
                                            if (dist0 - 3u < p.rel_extent) d3 = fma(rq[qi], tg_rp_f[(dist0 - 3u - d_lo) * 16u + lane], d3);
                                        } else {
                                            if (dist0 < p.rel_extent)      d0 = fma(rq[qi], rel_t ? rel_proj[ulong(dist0) * p.d_rel + lane] : rel_proj[ulong(lane) * p.rel_extent + dist0], d0);
                                            if (dist0 - 1u < p.rel_extent) d1 = fma(rq[qi], rel_t ? rel_proj[ulong(dist0 - 1u) * p.d_rel + lane] : rel_proj[ulong(lane) * p.rel_extent + (dist0 - 1u)], d1);
                                            if (dist0 - 2u < p.rel_extent) d2 = fma(rq[qi], rel_t ? rel_proj[ulong(dist0 - 2u) * p.d_rel + lane] : rel_proj[ulong(lane) * p.rel_extent + (dist0 - 2u)], d2);
                                            if (dist0 - 3u < p.rel_extent) d3 = fma(rq[qi], rel_t ? rel_proj[ulong(dist0 - 3u) * p.d_rel + lane] : rel_proj[ulong(lane) * p.rel_extent + (dist0 - 3u)], d3);
                                        }
                                    }
                                }
                                float s0 = simd_sum(d0), s1 = simd_sum(d1), s2 = simd_sum(d2), s3 = simd_sum(d3);
                                float mt = max(max(s0, s1), max(s2, s3));
                                float mn = max(m_val[qi], mt);
                                float alpha = (m_val[qi] == -INFINITY) ? 0.0f : exp2(m_val[qi] - mn);
                                float w0 = exp2(s0 - mn), w1 = exp2(s1 - mn), w2 = exp2(s2 - mn), w3 = exp2(s3 - mn);
                                m_val[qi] = mn;
                                l_val[qi] = fma(l_val[qi], alpha, (w0 + w1) + (w2 + w3));
                                acc[qi] = fma(w0 * tg_vs[j + 0u], float4(tv_i4[(j + 0u) * 32u + lane]), acc[qi] * alpha);
                                acc[qi] = fma(w1 * tg_vs[j + 1u], float4(tv_i4[(j + 1u) * 32u + lane]), acc[qi]);
                                acc[qi] = fma(w2 * tg_vs[j + 2u], float4(tv_i4[(j + 2u) * 32u + lane]), acc[qi]);
                                acc[qi] = fma(w3 * tg_vs[j + 3u], float4(tv_i4[(j + 3u) * 32u + lane]), acc[qi]);
                            } else {
                                for (uint jj = 0u; jj < 4u; ++jj) {
                                    uint kp = kbase + jj;
                                    if (kp >= klo[qi]) {
                                        float4 kv = float4(tk_i4[(j + jj) * 32u + lane]);
                                        float4 vv = float4(tv_i4[(j + jj) * 32u + lane]);
                                        float dqk = dot(qv[qi], kv) * tg_ks[j + jj];
                                        if (has_rel_tile && lane < p.d_rel) {
                                            uint dist = qpos[qi] - kp;
                                            if (dist < p.rel_extent) {
                                                float rpv = stage_rp ? tg_rp_f[(dist - d_lo) * 16u + lane]
                                                                     : (rel_t ? rel_proj[ulong(dist) * p.d_rel + lane]
                                                                              : rel_proj[ulong(lane) * p.rel_extent + dist]);
                                                dqk = fma(rq[qi], rpv, dqk);
                                            }
                                        }
                                        float score = simd_sum(dqk);
                                        float mn = max(m_val[qi], score);
                                        float alpha = (m_val[qi] == -INFINITY) ? 0.0f : exp2(m_val[qi] - mn);
                                        float pw = exp2(score - mn);
                                        m_val[qi] = mn;
                                        l_val[qi] = fma(l_val[qi], alpha, pw);
                                        acc[qi] = fma(vv, pw * tg_vs[j + jj], acc[qi] * alpha);
                                    }
                                }
                            }
                        }
                    }
                }
                for (; j < n_tile; ++j) {
                    uint kp = tk + j;
                    float4 kv = float4(tk_i4[j * 32u + lane]);
                    float4 vv = float4(tv_i4[j * 32u + lane]);
                    float ks = tg_ks[j];
                    float vs = tg_vs[j];
                    #pragma clang loop unroll(full)
                    for (uint qi = 0u; qi < QPS; ++qi) {
                        if (qact[qi] && kp >= klo[qi]) {
                            float dqk = dot(qv[qi], kv) * ks;
                            if (has_rel_tile && lane < p.d_rel) {
                                uint dist = qpos[qi] - kp;
                                if (dist < p.rel_extent) {
                                    float rpv = stage_rp ? tg_rp_f[(dist - d_lo) * 16u + lane]
                                                         : (rel_t ? rel_proj[ulong(dist) * p.d_rel + lane]
                                                                  : rel_proj[ulong(lane) * p.rel_extent + dist]);
                                    dqk = fma(rq[qi], rpv, dqk);
                                }
                            }
                            float score = simd_sum(dqk);
                            float mn = max(m_val[qi], score);
                            float alpha = (m_val[qi] == -INFINITY) ? 0.0f : exp2(m_val[qi] - mn);
                            float pw = exp2(score - mn);
                            m_val[qi] = mn;
                            l_val[qi] = fma(l_val[qi], alpha, pw);
                            acc[qi] = fma(vv, pw * vs, acc[qi] * alpha);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (any_qact) {
        // Generic prefix path (head_dim != 128) with exp2() online softmax.
        uint pref_start = max(b_lo, min_klo);
        bool any_rel_pref = (p.d_rel > 0u && pref_start < pref_end && max_qpos < pref_end + p.rel_extent);
        for (uint kp = pref_start; kp < pref_end; ++kp) {
            uint slot = (p.sliding > 0u) ? (pow2_cap ? (kp & cap_mask) : (kp % p.kv_cap)) : kp;
            ulong koff4 = (ulong(slot) * p.nk + kh) * hd4;
            float4 kv = float4(0.0f);
            float4 vv = float4(0.0f);
            float ks = 1.0f;
            float vs = 1.0f;
            if (p.kv_int8 == 0u) {
                if (lane < hd4) {
                    kv = float4(kh4[koff4 + lane]);
                    vv = float4(vh4[koff4 + lane]);
                }
            } else {
                ks = float(k_scales[ulong(slot) * p.nk + kh]);
                vs = float(v_scales[ulong(slot) * p.nk + kh]);
                if (lane < hd4) {
                    kv = float4(ki4[koff4 + lane]);
                    vv = float4(vi4[koff4 + lane]);
                }
            }
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < QPS; ++qi) {
                if (qact[qi] && kp >= klo[qi]) {
                    float dqk = (lane < hd4) ? dot(qv[qi], kv) : 0.0f;
                    if (p.kv_int8 != 0u) dqk *= ks;
                    if (any_rel_pref) {
                        uint dist = qpos[qi] - kp;
                        if (dist < p.rel_extent && lane < p.d_rel) {
                            float rpv = rel_t ? rel_proj[ulong(dist) * p.d_rel + lane]
                                              : rel_proj[ulong(lane) * p.rel_extent + dist];
                            dqk = fma(rq[qi], rpv, dqk);
                        }
                    }
                    float score = simd_sum(dqk);
                    float mn = max(m_val[qi], score);
                    float alpha = (m_val[qi] == -INFINITY) ? 0.0f : exp2(m_val[qi] - mn);
                    float pw = exp2(score - mn);
                    m_val[qi] = mn;
                    l_val[qi] = fma(l_val[qi], alpha, pw);
                    if (lane < hd4) acc[qi] = fma(vv, pw * vs, acc[qi] * alpha);
                }
            }
        }
    }

    if (!any_qact) return;

    // 2) Active batch / tree keys assigned strictly by logical position `base_pos + depth[j]` into `[b_lo, b_hi)`.
    if (b_hi > p.base_pos && b_lo <= max_qpos) {
        for (uint j = 0u; j < p.count; ++j) {
            uint j_dep = (tree && j < 16u) ? uint(tm.depths[j]) : j;
            uint k_log_pos = p.base_pos + j_dep;
            if (k_log_pos < b_lo || k_log_pos >= b_hi) continue;
            uint kp = p.base_pos + j;
            uint slot = (p.sliding > 0u) ? (pow2_cap ? (kp & cap_mask) : (kp % p.kv_cap)) : kp;
            ulong koff4 = (ulong(slot) * p.nk + kh) * hd4;
            float4 kv = float4(0.0f);
            float4 vv = float4(0.0f);
            float ks = 1.0f;
            float vs = 1.0f;
            if (p.kv_int8 == 0u) {
                if (lane < hd4) {
                    kv = float4(kh4[koff4 + lane]);
                    vv = float4(vh4[koff4 + lane]);
                }
            } else {
                ks = float(k_scales[ulong(slot) * p.nk + kh]);
                vs = float(v_scales[ulong(slot) * p.nk + kh]);
                if (lane < hd4) {
                    kv = float4(ki4[koff4 + lane]);
                    vv = float4(vi4[koff4 + lane]);
                }
            }
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < QPS; ++qi) {
                if (qact[qi]) {
                    uint t = (q_base + qi) / gqa;
                    bool valid = tree ? (t < 16u && (((tm.anc_mask[t] >> j) & 1u) != 0u)) : (j <= t);
                    if (valid && k_log_pos >= klo[qi]) {
                        float dqk = (lane < hd4) ? dot(qv[qi], kv) : 0.0f;
                        if (p.kv_int8 != 0u) dqk *= ks;
                        if (p.d_rel > 0u) {
                            uint dist = qpos[qi] - k_log_pos;
                            if (dist < p.rel_extent && lane < p.d_rel) {
                                float rpv = rel_t ? rel_proj[ulong(dist) * p.d_rel + lane]
                                                  : rel_proj[ulong(lane) * p.rel_extent + dist];
                                dqk = fma(rq[qi], rpv, dqk);
                            }
                        }
                        float score = simd_sum(dqk);
                        float mn = max(m_val[qi], score);
                        float alpha = (m_val[qi] == -INFINITY) ? 0.0f : exp2(m_val[qi] - mn);
                        float pw = exp2(score - mn);
                        m_val[qi] = mn;
                        l_val[qi] = fma(l_val[qi], alpha, pw);
                        if (lane < hd4) acc[qi] = fma(vv, pw * vs, acc[qi] * alpha);
                    }
                }
            }
        }
    }

    if (n_splits == 1u) {
        bool use_sink = (p.has_sink & 1u) != 0u;
        bool use_gate = (p.has_gate & 1u) != 0u;
        bool write_xh = (p.has_gate & 2u) != 0u;
        device float4 *out4 = reinterpret_cast<device float4 *>(out);
        device half4 *out_h4 = reinterpret_cast<device half4 *>(out_h);
        device const float4 *gate4 = reinterpret_cast<device const float4 *>(gate);
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < QPS; ++qi) {
            if (qact[qi]) {
                uint qf = q_base + qi;
                uint t = qf / gqa;
                uint h = kh * gqa + (qf % gqa);
                float sink_v = use_sink ? sinks[ulong(t) * p.nq + h] : -1e30f;
                float ml_x = (l_val[qi] > 0.0f) ? (m_val[qi] * kLn2) : -1e30f;
                float m_max = max(sink_v, ml_x);
                float w = (l_val[qi] > 0.0f) ? metal::fast::exp(ml_x - m_max) : 0.0f;
                float l_tot = use_sink ? metal::fast::exp(sink_v - m_max) : 0.0f;
                float lv = l_val[qi] * w;
                if (lv > 0.0f) l_tot += lv;
                float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
                if (lane < hd4) {
                    float4 res = ((w > 0.0f) ? (acc[qi] * w) : float4(0.0f)) * inv_l;
                    ulong qoff4 = (ulong(t) * p.nq + h) * hd4;
                    if (use_gate) {
                        float4 g = gate4[qoff4 + lane];
                        res /= (float4(1.0f) + metal::fast::exp(-g));
                    }
                    out4[qoff4 + lane] = res;
                    if (write_xh) out_h4[qoff4 + lane] = half4(res);
                }
            }
        }
        return;
    }

    device float4 *po4 = reinterpret_cast<device float4 *>(part_o);
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < QPS; ++qi) {
        if (qact[qi]) {
            uint qf = q_base + qi;
            uint t = qf / gqa;
            uint h = kh * gqa + (qf % gqa);
            ulong pidx = (ulong(t) * p.nq + h) * n_splits + s;
            if (lane == 0u) part_ml[pidx] = float2((l_val[qi] > 0.0f) ? (m_val[qi] * kLn2) : -1e30f, l_val[qi]);
            if (lane < hd4) po4[pidx * hd4 + lane] = acc[qi];
        }
    }
}

kernel void ops_attn_split_batch(device const float *q_buf [[buffer(0)]],
                                 device const uchar *k_cache [[buffer(1)]],
                                 device const uchar *v_cache [[buffer(2)]],
                                 device const half *k_scales [[buffer(3)]],
                                 device const half *v_scales [[buffer(4)]],
                                 device const float *rel_q [[buffer(5)]],
                                 device const float *rel_proj [[buffer(6)]],
                                 device float2 *part_ml [[buffer(7)]],
                                 device float *part_o [[buffer(8)]],
                                 constant OpsAttnParams &p [[buffer(9)]],
                                 constant OpsTreeMeta &tm [[buffer(10)]],
                                 device const float *sinks [[buffer(11)]],
                                 device const float *gate [[buffer(12)]],
                                 device float *out [[buffer(13)]],
                                 device half *out_h [[buffer(14)]],
                                 uint3 tgid [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup uint4 tg_k[16 * 16];  // 4 KB (16 keys x 128 halfs or 128 int8s)
    threadgroup uint4 tg_v[16 * 16];  // 4 KB (16 keys x 128 halfs or 128 int8s)
    threadgroup float4 tg_rp[32 * 4]; // 2 KB (32 rel distances x 16 floats)
    threadgroup float tg_ks[16];      // 64 B (INT8 K scales)
    threadgroup float tg_vs[16];      // 64 B (INT8 V scales) -> 10.1 KB total (3 TGs/core!)
    ops_attn_split_batch_impl<1u>(q_buf, k_cache, v_cache, k_scales, v_scales, rel_q, rel_proj,
                                  part_ml, part_o, p, tm, sinks, gate, out, out_h, tg_k, tg_v, tg_rp, tg_ks, tg_vs, tgid, lane, sg, nsg);
}

kernel void ops_attn_split_batch_q2(device const float *q_buf [[buffer(0)]],
                                    device const uchar *k_cache [[buffer(1)]],
                                    device const uchar *v_cache [[buffer(2)]],
                                    device const half *k_scales [[buffer(3)]],
                                    device const half *v_scales [[buffer(4)]],
                                    device const float *rel_q [[buffer(5)]],
                                    device const float *rel_proj [[buffer(6)]],
                                    device float2 *part_ml [[buffer(7)]],
                                    device float *part_o [[buffer(8)]],
                                    constant OpsAttnParams &p [[buffer(9)]],
                                    constant OpsTreeMeta &tm [[buffer(10)]],
                                    device const float *sinks [[buffer(11)]],
                                    device const float *gate [[buffer(12)]],
                                    device float *out [[buffer(13)]],
                                    device half *out_h [[buffer(14)]],
                                    uint3 tgid [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup uint4 tg_k[16 * 16];
    threadgroup uint4 tg_v[16 * 16];
    threadgroup float4 tg_rp[32 * 4];
    threadgroup float tg_ks[16];
    threadgroup float tg_vs[16];
    ops_attn_split_batch_impl<2u>(q_buf, k_cache, v_cache, k_scales, v_scales, rel_q, rel_proj,
                                  part_ml, part_o, p, tm, sinks, gate, out, out_h, tg_k, tg_v, tg_rp, tg_ks, tg_vs, tgid, lane, sg, nsg);
}

kernel void ops_attn_split_batch_q3(device const float *q_buf [[buffer(0)]],
                                    device const uchar *k_cache [[buffer(1)]],
                                    device const uchar *v_cache [[buffer(2)]],
                                    device const half *k_scales [[buffer(3)]],
                                    device const half *v_scales [[buffer(4)]],
                                    device const float *rel_q [[buffer(5)]],
                                    device const float *rel_proj [[buffer(6)]],
                                    device float2 *part_ml [[buffer(7)]],
                                    device float *part_o [[buffer(8)]],
                                    constant OpsAttnParams &p [[buffer(9)]],
                                    constant OpsTreeMeta &tm [[buffer(10)]],
                                    device const float *sinks [[buffer(11)]],
                                    device const float *gate [[buffer(12)]],
                                    device float *out [[buffer(13)]],
                                    device half *out_h [[buffer(14)]],
                                    uint3 tgid [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup uint4 tg_k[16 * 16];  // 4 KB (16 keys x 128 halfs or 128 int8s)
    threadgroup uint4 tg_v[16 * 16];  // 4 KB (16 keys x 128 halfs or 128 int8s)
    threadgroup float4 tg_rp[32 * 4]; // 2 KB (32 rel distances x 16 floats)
    threadgroup float tg_ks[16];      // 64 B (INT8 K scales)
    threadgroup float tg_vs[16];      // 64 B (INT8 V scales) -> 10.1 KB total (3 TGs/core!)
    ops_attn_split_batch_impl<3u>(q_buf, k_cache, v_cache, k_scales, v_scales, rel_q, rel_proj,
                                  part_ml, part_o, p, tm, sinks, gate, out, out_h, tg_k, tg_v, tg_rp, tg_ks, tg_vs, tgid, lane, sg, nsg);
}

struct OpsTreeKvParams {
    uint base_pos;
    uint keep;
    uint nk;
    uint head_dim;
    uint kv_cap;
    uint sliding;
    uint kv_int8;
    uint pad0;
    uchar path[16];
};

// Compact accepted speculative tree KV slots in-place: slot(base_pos + path[j]) -> slot(base_pos + j).
// Grid: (nk, 1, 1), TG = 32 (1 SIMD per KV head; strictly sequential j = 0..keep-1 so path[j] >= j never clobbers!).
kernel void ops_tree_accept_kv(device uchar *k_cache [[buffer(0)]],
                               device uchar *v_cache [[buffer(1)]],
                               device half *k_scales [[buffer(2)]],
                               device half *v_scales [[buffer(3)]],
                               constant OpsTreeKvParams &p [[buffer(4)]],
                               uint kh [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    if (kh >= p.nk) return;
    bool pow2_cap = (p.sliding > 0u) && ((p.kv_cap & (p.kv_cap - 1u)) == 0u);
    uint cap_mask = p.kv_cap - 1u;
    uint hd4 = p.head_dim >> 2;
    device half4 *kh4 = reinterpret_cast<device half4 *>(k_cache);
    device half4 *vh4 = reinterpret_cast<device half4 *>(v_cache);
    device char4 *ki4 = reinterpret_cast<device char4 *>(k_cache);
    device char4 *vi4 = reinterpret_cast<device char4 *>(v_cache);
    for (uint j = 0u; j < p.keep; ++j) {
        uint src_idx = uint(p.path[j]);
        if (src_idx == j) continue;
        uint sp = p.base_pos + src_idx;
        uint dp = p.base_pos + j;
        uint s_slot = (p.sliding > 0u) ? (pow2_cap ? (sp & cap_mask) : (sp % p.kv_cap)) : sp;
        uint d_slot = (p.sliding > 0u) ? (pow2_cap ? (dp & cap_mask) : (dp % p.kv_cap)) : dp;
        ulong soff4 = (ulong(s_slot) * p.nk + kh) * hd4;
        ulong doff4 = (ulong(d_slot) * p.nk + kh) * hd4;
        for (uint d = lane; d < hd4; d += 32u) {
            if (p.kv_int8 == 0u) {
                kh4[doff4 + d] = kh4[soff4 + d];
                vh4[doff4 + d] = vh4[soff4 + d];
            } else {
                ki4[doff4 + d] = ki4[soff4 + d];
                vi4[doff4 + d] = vi4[soff4 + d];
            }
        }
        if (p.kv_int8 != 0u && lane == 0u) {
            k_scales[ulong(d_slot) * p.nk + kh] = k_scales[ulong(s_slot) * p.nk + kh];
            v_scales[ulong(d_slot) * p.nk + kh] = v_scales[ulong(s_slot) * p.nk + kh];
        }
        simdgroup_barrier(mem_flags::mem_device);
    }
}

struct OpsTreeKvLayerItem {
    uint64_t k_addr;
    uint64_t v_addr;
    uint64_t ks_addr;
    uint64_t vs_addr;
    uint nk;
    uint head_dim;
    uint kv_cap;
    uint sliding;
};

// Single-dispatch batched tree KV compaction across ALL layers (48 dispatches -> 1!).
// Grid: (max_nk, n_layers, 1), TG = 32. p.pad0 carries n_layers.
kernel void ops_tree_accept_kv_batch(device const OpsTreeKvLayerItem *items [[buffer(0)]],
                                     constant OpsTreeKvParams &p [[buffer(1)]],
                                     uint2 tgid [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    uint kh = tgid.x;
    uint li = tgid.y;
    if (li >= p.pad0) return;
    OpsTreeKvLayerItem it = items[li];
    if (kh >= it.nk) return;
    bool pow2_cap = (it.sliding > 0u) && ((it.kv_cap & (it.kv_cap - 1u)) == 0u);
    uint cap_mask = it.kv_cap - 1u;
    uint hd4 = it.head_dim >> 2;
    device half4 *kh4 = reinterpret_cast<device half4 *>(it.k_addr);
    device half4 *vh4 = reinterpret_cast<device half4 *>(it.v_addr);
    device char4 *ki4 = reinterpret_cast<device char4 *>(it.k_addr);
    device char4 *vi4 = reinterpret_cast<device char4 *>(it.v_addr);
    device half *k_scales = reinterpret_cast<device half *>(it.ks_addr);
    device half *v_scales = reinterpret_cast<device half *>(it.vs_addr);
    for (uint j = 0u; j < p.keep; ++j) {
        uint src_idx = uint(p.path[j]);
        if (src_idx == j) continue;
        uint sp = p.base_pos + src_idx;
        uint dp = p.base_pos + j;
        uint s_slot = (it.sliding > 0u) ? (pow2_cap ? (sp & cap_mask) : (sp % it.kv_cap)) : sp;
        uint d_slot = (it.sliding > 0u) ? (pow2_cap ? (dp & cap_mask) : (dp % it.kv_cap)) : dp;
        ulong soff4 = (ulong(s_slot) * it.nk + kh) * hd4;
        ulong doff4 = (ulong(d_slot) * it.nk + kh) * hd4;
        for (uint d = lane; d < hd4; d += 32u) {
            if (p.kv_int8 == 0u) {
                kh4[doff4 + d] = kh4[soff4 + d];
                vh4[doff4 + d] = vh4[soff4 + d];
            } else {
                ki4[doff4 + d] = ki4[soff4 + d];
                vi4[doff4 + d] = vi4[soff4 + d];
            }
        }
        if (p.kv_int8 != 0u && lane == 0u) {
            k_scales[ulong(d_slot) * it.nk + kh] = k_scales[ulong(s_slot) * it.nk + kh];
            v_scales[ulong(d_slot) * it.nk + kh] = v_scales[ulong(s_slot) * it.nk + kh];
        }
        simdgroup_barrier(mem_flags::mem_device);
    }
}

// Merge split-K FlashDecode partitions with optional attention sink and sigmoid gate.
// Parallel 1-SIMD weight computation + deterministic sequential l_tot + float4 vectorized reduction (splits <= 128).
kernel void ops_attn_split_reduce(device const float2 *part_ml [[buffer(0)]],
                                  device const float *part_o [[buffer(1)]],
                                  device const float *sinks [[buffer(2)]],
                                  device const float *gate [[buffer(3)]],
                                  device float *out [[buffer(4)]],
                                  constant OpsAttnParams &p [[buffer(5)]],
                                  device half *out_h [[buffer(6)]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.nq || t >= p.count) return;
    ulong pbase = (ulong(t) * p.nq + h) * p.splits;
    bool use_sink = (p.has_sink & 1u) != 0u;
    bool use_gate = (p.has_gate & 1u) != 0u;
    bool write_xh = (p.has_gate & 2u) != 0u;
    if (p.splits <= 128u && (p.head_dim & 3u) == 0u && p.head_dim <= 128u) {
        threadgroup float ws[128];
        threadgroup float ls[128];
        float sink_v = use_sink ? sinks[ulong(t) * p.nq + h] : -1e30f;
        float lm = -1e30f;
        for (uint s = lane; s < p.splits; s += 32u) {
            float2 ml = part_ml[pbase + s];
            if (ml.y > 0.0f) lm = max(lm, ml.x);
        }
        float m_max = max(sink_v, simd_max(lm));
        for (uint s = lane; s < p.splits; s += 32u) {
            float2 ml = part_ml[pbase + s];
            float w = (ml.y > 0.0f) ? metal::fast::exp(ml.x - m_max) : 0.0f;
            ws[s] = w;
            ls[s] = ml.y * w;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float inv_l = 0.0f;
        if (lane == 0u) {
            float l_tot = use_sink ? metal::fast::exp(sink_v - m_max) : 0.0f;
            for (uint s = 0u; s < p.splits; ++s) {
                float lv = ls[s];
                if (lv > 0.0f) l_tot += lv;
            }
            inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        }
        inv_l = simd_broadcast(inv_l, 0u);
        uint hd4 = p.head_dim >> 2;
        if (lane < hd4) {
            device const float4 *po4 = reinterpret_cast<device const float4 *>(part_o);
            float4 acc = float4(0.0f);
            for (uint s = 0u; s < p.splits; ++s) {
                float wv = ws[s];
                if (wv > 0.0f) acc += po4[(pbase + s) * hd4 + lane] * wv;
            }
            float4 res = acc * inv_l;
            ulong qoff4 = (ulong(t) * p.nq + h) * hd4;
            if (use_gate) {
                float4 g = reinterpret_cast<device const float4 *>(gate)[qoff4 + lane];
                res /= (float4(1.0f) + metal::fast::exp(-g));
            }
            reinterpret_cast<device float4 *>(out)[qoff4 + lane] = res;
            if (write_xh) reinterpret_cast<device half4 *>(out_h)[qoff4 + lane] = half4(res);
        }
        return;
    }
    float m_max = use_sink ? sinks[ulong(t) * p.nq + h] : -1e30f;
    for (uint s = 0u; s < p.splits; ++s) {
        float2 ml = part_ml[pbase + s];
        if (ml.y > 0.0f) m_max = max(m_max, ml.x);
    }
    float l_tot = use_sink ? metal::fast::exp(sinks[ulong(t) * p.nq + h] - m_max) : 0.0f;
    for (uint s = 0u; s < p.splits; ++s) {
        float2 ml = part_ml[pbase + s];
        if (ml.y > 0.0f) l_tot += ml.y * metal::fast::exp(ml.x - m_max);
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    ulong qoff = (ulong(t) * p.nq + h) * p.head_dim;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float acc = 0.0f;
        for (uint s = 0u; s < p.splits; ++s) {
            float2 ml = part_ml[pbase + s];
            if (ml.y > 0.0f) {
                acc += part_o[(pbase + s) * p.head_dim + d] * metal::fast::exp(ml.x - m_max);
            }
        }
        float v = acc * inv_l;
        if (use_gate) {
            float g = gate[qoff + d];
            v /= (1.0f + metal::fast::exp(-g));
        }
        out[qoff + d] = v;
        if (write_xh) out_h[qoff + d] = half(v);
    }
}

// ============================================================================
// Unified Bounded-SLRU Routed MoE Primitives (`ops_moe_*`)
// Supports Native NVFP4 (+ per-expert weight_scale_2), Native MXFP8, and
// 4-bit g64 Affine expert slabs resident in `ExpertCache`.
// ============================================================================

struct OpsRouteParams {
    uint count;
    uint n_experts;
    uint top_k;
    uint use_sigmoid; // 1 = sigmoid + bias selection, normalize selected; 0 = softmax
    uint has_bias;
    float route_scale;
};

// Sigmoid (or softmax) router top-K selection (supports up to 1024 experts, top_k <= 16).
// Uses parallel 8-SIMD reduction for top-K selection (~10x faster than single-thread scan!).
kernel void ops_moe_route(device const float *logits [[buffer(0)]],
                          device const float *bias [[buffer(1)]],
                          device uint *top_ids [[buffer(2)]],
                          device float *top_wts [[buffer(3)]],
                          constant OpsRouteParams &p [[buffer(4)]],
                          uint t [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scores[1024];
    threadgroup float biased[1024];
    threadgroup float sm_v[8];
    threadgroup uint sm_i[8];
    threadgroup float sel_w[16];
    if (t >= p.count || p.n_experts > 1024u) return;
    ulong lbase = ulong(t) * p.n_experts;

    if (p.use_sigmoid != 0u) {
        for (uint e = tid; e < p.n_experts; e += 256u) {
            float s = 1.0f / (1.0f + exp(-logits[lbase + e]));
            scores[e] = s;
            biased[e] = s + ((p.has_bias != 0u) ? bias[e] : 0.0f);
        }
    } else {
        float lmax = -1e30f;
        for (uint e = tid; e < p.n_experts; e += 256u) {
            float v = logits[lbase + e];
            scores[e] = v;
            lmax = max(lmax, v);
        }
        lmax = simd_max(lmax);
        if (lane == 0u) sm_v[sg] = lmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float mx = simd_max(lane < 8u ? sm_v[lane] : -1e30f);
            if (lane == 0u) sm_v[0] = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mx = sm_v[0];
        float lsum = 0.0f;
        for (uint e = tid; e < p.n_experts; e += 256u) {
            float ex = exp(scores[e] - mx);
            scores[e] = ex;
            lsum += ex;
        }
        lsum = simd_sum(lsum);
        if (lane == 0u) sm_v[sg] = lsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 8u ? sm_v[lane] : 0.0f);
            if (lane == 0u) sm_v[0] = 1.0f / tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sm_v[0];
        for (uint e = tid; e < p.n_experts; e += 256u) {
            float s = scores[e] * inv;
            scores[e] = s;
            biased[e] = s + ((p.has_bias != 0u) ? bias[e] : 0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong obase = ulong(t) * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        float bv = -1e30f;
        uint bi = 0xFFFFFFFFu;
        for (uint e = tid; e < p.n_experts; e += 256u) {
            float v = biased[e];
            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(bv, off);
            uint oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { sm_v[sg] = bv; sm_i[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float v = (lane < 8u) ? sm_v[lane] : -1e30f;
            uint id = (lane < 8u) ? sm_i[lane] : 0xFFFFFFFFu;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(v, off);
                uint oi = simd_shuffle_down(id, off);
                if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
            }
            if (lane == 0u) {
                uint best_e = (id < p.n_experts) ? id : 0u;
                biased[best_e] = -1e30f;
                top_ids[obase + k] = best_e;
                sel_w[k] = scores[best_e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float wsum = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) wsum += sel_w[k];
        float inv = p.route_scale / (wsum + 1e-20f);
        for (uint k = 0u; k < p.top_k; ++k) top_wts[obase + k] = sel_w[k] * inv;
    }
}

// Zero-barrier 1-SIMD sigmoid top-K router for n_experts <= 128, top_k <= 16 (6x faster than 16-barrier TG!).
kernel void ops_moe_route_128(device const float *logits [[buffer(0)]],
                              device const float *bias [[buffer(1)]],
                              device uint *top_ids [[buffer(2)]],
                              device float *top_wts [[buffer(3)]],
                              constant OpsRouteParams &p [[buffer(4)]],
                              uint t [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    if (t >= p.count) return;
    ulong lbase = ulong(t) * p.n_experts;
    float sc[4], bi[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        uint e = j * 32u + lane;
        if (e < p.n_experts) {
            float s = 1.0f / (1.0f + exp(-logits[lbase + e]));
            sc[j] = s;
            bi[j] = s + ((p.has_bias != 0u) ? bias[e] : 0.0f);
        } else {
            sc[j] = 0.0f;
            bi[j] = -1e30f;
        }
    }
    ulong obase = ulong(t) * p.top_k;
    float my_sel_w = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        float bv = bi[0];
        uint be = lane;
        float bs = sc[0];
        #pragma clang loop unroll(full)
        for (uint j = 1u; j < 4u; ++j) {
            uint e = j * 32u + lane;
            if (bi[j] > bv || (bi[j] == bv && e < be)) { bv = bi[j]; be = e; bs = sc[j]; }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(bv, off);
            uint oe = simd_shuffle_down(be, off);
            float os = simd_shuffle_down(bs, off);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; bs = os; }
        }
        uint win_e = simd_broadcast(be, 0u);
        float win_s = simd_broadcast(bs, 0u);
        if (lane == k) my_sel_w = win_s;
        if (lane == 0u) top_ids[obase + k] = win_e;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            if (j * 32u + lane == win_e) bi[j] = -1e30f;
        }
    }
    float wsum = simd_sum(my_sel_w);
    if (lane < p.top_k) {
        top_wts[obase + lane] = my_sel_w * (p.route_scale / (wsum + 1e-20f));
    }
}

struct OpsMoePlanePtr {
    uint64_t gate_addr;
    uint64_t up_addr;
    uint64_t down_addr;
    float gate_scale2;
    float up_scale2;
    float down_scale2;
    uint pad;
};

struct OpsMoeParams {
    uint count;         // number of tokens M
    uint top_k;         // active experts per token (e.g. 8)
    uint hidden;        // e.g. 2304 / 4608
    uint inter;         // e.g. 1152 / 2304
    uint fmt;           // 0 = NVFP4 (g16), 1 = MXFP8 (g32), 2 = Affine 4-bit (g64 BF16)
    uint act_mode;      // 0 = standard SwiGLU, 1 = SoftcappedSwiGLU(gate_cap, up_cap)
    float gate_cap;
    float up_cap;
    uint n_experts;     // total routed experts (used by ops_moe_build_buckets)
    uint fixed_buckets; // >0 = host-provided bucket count; 0 = read bucket_meta[0]
    uint tile_m;        // bucket tile size: 8 for SIMT, 64/128 for Metal 4.1 NAX
    uint fuse_flags;    // bit0=fused norm on x, bit1=fused static k=4 sconv on out, bit2=add resid
    float norm_eps;
    float conv_inv_scale;
    uint pad0;
    uint pad1;
};

inline float ops_moe_dot_row(uint64_t base_addr, uint row, uint cols, uint rows, uint fmt,
                             device const float *x, uint lane) {
    float acc = 0.0f;
    if (fmt == 0u) {
        // NVFP4: coalesced 64-bit uint2 loads (16 weights = 1 group per lane per step).
        device const uchar *w_base = reinterpret_cast<device const uchar *>(base_addr);
        ulong w_bytes = ulong(rows) * (cols >> 1);
        device const uint2 *w64 = reinterpret_cast<device const uint2 *>(w_base + ulong(row) * (cols >> 1));
        device const uchar *sc = w_base + w_bytes + ulong(row) * (cols >> 4);
        device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
        for (uint g = lane; g < (cols >> 4); g += 32u) {
            uint2 pk = w64[g];
            float s = float(kQuantFp8E4M3[sc[g]]);
            float4 w0 = float4(quant_decode_fp4_u16(ushort(pk.x & 0xFFFFu)));
            float4 w1 = float4(quant_decode_fp4_u16(ushort(pk.x >> 16)));
            float4 w2 = float4(quant_decode_fp4_u16(ushort(pk.y & 0xFFFFu)));
            float4 w3 = float4(quant_decode_fp4_u16(ushort(pk.y >> 16)));
            uint xoff = g * 4u;
            float d = dot(w0, x4[xoff + 0u]) + dot(w1, x4[xoff + 1u])
                    + dot(w2, x4[xoff + 2u]) + dot(w3, x4[xoff + 3u]);
            acc = fma(d, s, acc);
        }
    } else if (fmt == 1u) {
        // MXFP8: weights [rows, cols] uint8 E4M3, scales [rows, cols/32] uint8 UE8M0.
        device const uchar *w_base = reinterpret_cast<device const uchar *>(base_addr);
        ulong w_bytes = ulong(rows) * cols;
        device const uint2 *w64 = reinterpret_cast<device const uint2 *>(w_base + ulong(row) * cols);
        device const uchar *sc = w_base + w_bytes + ulong(row) * (cols >> 5);
        device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
        for (uint g = lane; g < (cols >> 5); g += 32u) {
            uint e = uint(sc[g]);
            float s = (e == 0u) ? 5.8774718e-39f : as_type<float>(e << 23);
            float d = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint2 pk = w64[g * 4u + j];
                d += dot(float4(quant_decode_fp8_u32(pk.x)), x4[g * 8u + j * 2u + 0u])
                   + dot(float4(quant_decode_fp8_u32(pk.y)), x4[g * 8u + j * 2u + 1u]);
            }
            acc = fma(d, s, acc);
        }
    } else {
        // Affine 4-bit g64 BF16 scales + biases.
        device const uchar *w_base = reinterpret_cast<device const uchar *>(base_addr);
        ulong w_bytes = ulong(rows) * (cols >> 1);
        ulong s_bytes = ulong(rows) * (cols >> 6) * 2u;
        device const uint *w32 = reinterpret_cast<device const uint *>(w_base + ulong(row) * (cols >> 1));
        device const ushort *sc = reinterpret_cast<device const ushort *>(w_base + w_bytes) + ulong(row) * (cols >> 6);
        device const ushort *bi = reinterpret_cast<device const ushort *>(w_base + w_bytes + s_bytes) + ulong(row) * (cols >> 6);
        device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
        for (uint col = 0u; col < cols; col += 256u) {
            if (col + lane * 8u < cols) {
                uint wi = (col >> 3) + lane;
                uint gi = (col >> 6) + (lane >> 3);
                uint pw = w32[wi];
                float s = unpack_bf16_1(sc[gi]);
                float b = unpack_bf16_1(bi[gi]);
                float4 wa = float4(pw & 15u, (pw >> 4) & 15u, (pw >> 8) & 15u, (pw >> 12) & 15u) * s + b;
                float4 wb = float4((pw >> 16) & 15u, (pw >> 20) & 15u, (pw >> 24) & 15u, pw >> 28) * s + b;
                uint xo = (col >> 2) + lane * 2u;
                acc += dot(wa, x4[xo]) + dot(wb, x4[xo + 1u]);
            }
        }
    }
    return simd_sum(acc);
}

inline float ops_moe_act(float g, float u, uint act_mode, float gc, float uc) {
    if (act_mode == 1u) {
        float sg = 1.0f / (1.0f + exp(-clamp(g, -40.0f, 40.0f)));
        return (ops_tanh(g / gc) * gc * sg) * (ops_tanh(u / uc) * uc);
    }
    return (g / (1.0f + exp(-clamp(g, -40.0f, 40.0f)))) * u;
}

// High-BW decode fused routed MoE gate+up+activation (v4):
// - Optional fused zero-barrier sigmoid top-K router (`fuse_flags & 8u`, eliminates 48 MoeRoute launches + 48 barriers!)
// - Single-pass `x` (+ optional on-the-fly RMSNorm) staging into half4 SRAM amortized across 16 rows/TG (2x better M5 wave balance!)
// - 256-entry half2 FP4 LUT + native 2x-rate half4 dots + FP32 scale accum + compact FP16 `mid`!
// Grid: ((inter + 15) / 16, count * top_k, 1), TG = 128 (4 SIMDs).
template<int FMT>
inline void ops_moe_load_16w(device const uchar *wb, ulong w_bytes, uint row, uint cols,
                             uint g, thread half4 &w0, thread half4 &w1, thread half4 &w2, thread half4 &w3,
                             thread float &sc) {
    if constexpr (FMT == 0) {
        uint2 pk = reinterpret_cast<device const uint2 *>(wb + ulong(row) * (cols >> 1))[g];
        sc = float(kQuantFp8E4M3[wb[w_bytes + ulong(row) * (cols >> 4) + g]]);
        w0 = quant_decode_fp4_u16(ushort(pk.x & 0xFFFFu));
        w1 = quant_decode_fp4_u16(ushort(pk.x >> 16));
        w2 = quant_decode_fp4_u16(ushort(pk.y & 0xFFFFu));
        w3 = quant_decode_fp4_u16(ushort(pk.y >> 16));
    } else {
        uint4 pk = reinterpret_cast<device const uint4 *>(wb + ulong(row) * cols)[g];
        uint e = uint(wb[w_bytes + ulong(row) * (cols >> 5) + (g >> 1)]);
        sc = (e == 0u) ? 0.0f : as_type<float>(e << 23);
        w0 = quant_decode_fp8_u32(pk.x);
        w1 = quant_decode_fp8_u32(pk.y);
        w2 = quant_decode_fp8_u32(pk.z);
        w3 = quant_decode_fp8_u32(pk.w);
    }
}

kernel void ops_moe_gate_up_act(device const float *x [[buffer(0)]],
                                device uint *top_ids [[buffer(1)]],
                                device const OpsMoePlanePtr *planes [[buffer(2)]],
                                device half *mid [[buffer(3)]],
                                constant OpsMoeParams &p [[buffer(4)]],
                                device const float *gamma [[buffer(5)]],
                                device const float *norm_sq [[buffer(6)]],
                                device const float *route_logits [[buffer(7)]],
                                device const float *route_bias [[buffer(8)]],
                                device float *top_wts [[buffer(9)]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)norm_sq;
    threadgroup half x_tg[4096];
    threadgroup float x_gsum[64];
    threadgroup float sm_sq[4];
    threadgroup uint tg_top_ids[16];
    uint slot = tgid.y;
    if (slot >= p.count * p.top_k) return;
    uint base_row = tgid.x * 16u;
    if (base_row >= p.inter) return;
    uint t = slot / p.top_k;
    uint cols = p.hidden;
    bool use_tg = (cols <= 4096u && (cols & 3u) == 0u);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x + ulong(t) * cols);
    bool do_norm = (p.fuse_flags & 1u) != 0u;
    bool do_route = (p.fuse_flags & 8u) != 0u && p.count == 1u && p.n_experts <= 128u && p.top_k <= 16u;
    device const float4 *g4 = reinterpret_cast<device const float4 *>(gamma);
    threadgroup half4 *xh4 = reinterpret_cast<threadgroup half4 *>(x_tg);
    float inv_rms = 1.0f;
    if (do_norm && (cols & 3u) == 0u) {
        uint cols4 = cols >> 2;
        float sq = 0.0f;
        for (uint j = tid; j < cols4; j += 128u) {
            float4 v = x4[j];
            sq += dot(v, v);
        }
        sq = simd_sum(sq);
        if (lane == 0u) sm_sq[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 4u ? sm_sq[lane] : 0.0f);
            if (lane == 0u) sm_sq[0] = rsqrt(tot / float(cols) + p.norm_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_rms = sm_sq[0];
    }
    if (do_route && sg == 0u) {
        bool has_bias = (p.fuse_flags & 16u) != 0u;
        float rscale = as_type<float>(p.pad0);
        float sc[4], bi[4];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint e = j * 32u + lane;
            if (e < p.n_experts) {
                float s = 1.0f / (1.0f + exp(-route_logits[e]));
                sc[j] = s;
                bi[j] = s + (has_bias ? route_bias[e] : 0.0f);
            } else {
                sc[j] = 0.0f;
                bi[j] = -1e30f;
            }
        }
        bool write_global = (tgid.x == 0u && tgid.y == 0u);
        float my_sel_w = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            float bv = bi[0];
            uint be = lane;
            float bs = sc[0];
            #pragma clang loop unroll(full)
            for (uint j = 1u; j < 4u; ++j) {
                uint e = j * 32u + lane;
                if (bi[j] > bv || (bi[j] == bv && e < be)) { bv = bi[j]; be = e; bs = sc[j]; }
            }
            for (uint off = 16u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(bv, off);
                uint oe = simd_shuffle_down(be, off);
                float os = simd_shuffle_down(bs, off);
                if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; bs = os; }
            }
            uint win_e = simd_broadcast(be, 0u);
            float win_s = simd_broadcast(bs, 0u);
            if (lane == k) my_sel_w = win_s;
            if (lane == 0u) {
                tg_top_ids[k] = win_e;
                if (write_global) top_ids[k] = win_e;
            }
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                if (j * 32u + lane == win_e) bi[j] = -1e30f;
            }
        }
        if (write_global) {
            float wsum = simd_sum(my_sel_w);
            if (lane < p.top_k) {
                top_wts[lane] = my_sel_w * (rscale / (wsum + 1e-20f));
            }
        }
    }
    if (use_tg) {
        if (p.fmt == 2u && (cols & 63u) == 0u) {
            uint ng = cols >> 6;
            uint sub_sg = lane >> 4;
            uint sub_lane = lane & 15u;
            for (uint g = sg * 2u + sub_sg; g < ng; g += 8u) {
                uint j = g * 16u + sub_lane;
                float4 v = x4[j];
                if (do_norm) v *= g4[j] * inv_rms;
                xh4[j] = half4(v);
                float gs = (v.x + v.y) + (v.z + v.w);
                gs += simd_shuffle_xor(gs, 8u);
                gs += simd_shuffle_xor(gs, 4u);
                gs += simd_shuffle_xor(gs, 2u);
                gs += simd_shuffle_xor(gs, 1u);
                if (sub_lane == 0u) x_gsum[g] = gs;
            }
        } else {
            uint cols4 = cols >> 2;
            for (uint j = tid; j < cols4; j += 128u) {
                float4 v = x4[j];
                if (do_norm) v *= g4[j] * inv_rms;
                xh4[j] = half4(v);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (do_route) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint eid = do_route ? tg_top_ids[slot] : top_ids[slot];
    OpsMoePlanePtr ep = planes[eid];

    // 16-lane 128B/256B coalesced NVFP4 (fmt==0) & MXFP8 (fmt==1) fast path:
    // Exact match (0.000e0) with 16-lane 4-tier ops_moe_gu_{nvfp4,mxfp8}_{s2,s4,s8,s16}!
    if (p.fmt == 0u || p.fmt == 1u) {
        uint sub_sg = lane >> 4;
        uint sub_lane = lane & 15u;
        uint r0 = base_row + sg * 4u + sub_sg * 2u;
        uint r1 = r0 + 1u;
        if (r0 >= p.inter) return;
        bool v1 = r1 < p.inter;
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
        device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
        ulong wb = (p.fmt == 0u) ? (ulong(p.inter) * (cols >> 1)) : (ulong(p.inter) * cols);
        uint s_stride = cols >> 4;
        threadgroup const uint4 *xh128 = reinterpret_cast<threadgroup const uint4 *>(x_tg);
        for (uint g = sub_lane; g < s_stride; g += 16u) {
            half4 a0, a1, a2, a3;
            if (use_tg) {
                uint4 p0 = xh128[g * 2u + 0u];
                uint4 p1 = xh128[g * 2u + 1u];
                a0 = as_type<half4>(p0.xy); a1 = as_type<half4>(p0.zw);
                a2 = as_type<half4>(p1.xy); a3 = as_type<half4>(p1.zw);
            } else {
                uint xo = g * 4u;
                a0 = half4(x4[xo + 0u] * (do_norm ? (g4[xo + 0u] * inv_rms) : float4(1.0f)));
                a1 = half4(x4[xo + 1u] * (do_norm ? (g4[xo + 1u] * inv_rms) : float4(1.0f)));
                a2 = half4(x4[xo + 2u] * (do_norm ? (g4[xo + 2u] * inv_rms) : float4(1.0f)));
                a3 = half4(x4[xo + 3u] * (do_norm ? (g4[xo + 3u] * inv_rms) : float4(1.0f)));
            }
            half4 w0, w1, w2, w3; float sc;
            if (p.fmt == 0u) {
                ops_moe_load_16w<0>(gb, wb, r0, cols, g, w0, w1, w2, w3, sc);
                ag0 = fma(float(half(dot(w0, a0) + dot(w1, a1) + dot(w2, a2) + dot(w3, a3))), sc, ag0);
                ops_moe_load_16w<0>(ub, wb, r0, cols, g, w0, w1, w2, w3, sc);
                au0 = fma(float(half(dot(w0, a0) + dot(w1, a1) + dot(w2, a2) + dot(w3, a3))), sc, au0);
                if (v1) {
                    ops_moe_load_16w<0>(gb, wb, r1, cols, g, w0, w1, w2, w3, sc);
                    ag1 = fma(float(half(dot(w0, a0) + dot(w1, a1) + dot(w2, a2) + dot(w3, a3))), sc, ag1);
                    ops_moe_load_16w<0>(ub, wb, r1, cols, g, w0, w1, w2, w3, sc);
                    au1 = fma(float(half(dot(w0, a0) + dot(w1, a1) + dot(w2, a2) + dot(w3, a3))), sc, au1);
                }
            } else {
                ops_moe_load_16w<1>(gb, wb, r0, cols, g, w0, w1, w2, w3, sc);
                ag0 = fma(float(half(dot(w0, a0) + dot(w1, a1) + dot(w2, a2) + dot(w3, a3))), sc, ag0);
                ops_moe_load_16w<1>(ub, wb, r0, cols, g, w0, w1, w2, w3, sc);
                au0 = fma(float(half(dot(w0, a0) + dot(w1, a1) + dot(w2, a2) + dot(w3, a3))), sc, au0);
                if (v1) {
                    ops_moe_load_16w<1>(gb, wb, r1, cols, g, w0, w1, w2, w3, sc);
                    ag1 = fma(float(half(dot(w0, a0) + dot(w1, a1) + dot(w2, a2) + dot(w3, a3))), sc, ag1);
                    ops_moe_load_16w<1>(ub, wb, r1, cols, g, w0, w1, w2, w3, sc);
                    au1 = fma(float(half(dot(w0, a0) + dot(w1, a1) + dot(w2, a2) + dot(w3, a3))), sc, au1);
                }
            }
        }
        float g0 = ops_half_simd_sum(ag0) * ep.gate_scale2;
        float u0 = ops_half_simd_sum(au0) * ep.up_scale2;
        if (sub_lane == 0u) {
            mid[ulong(slot) * p.inter + r0] = half(ops_moe_act(g0, u0, p.act_mode, p.gate_cap, p.up_cap));
        }
        if (v1) {
            float g1 = ops_half_simd_sum(ag1) * ep.gate_scale2;
            float u1 = ops_half_simd_sum(au1) * ep.up_scale2;
            if (sub_lane == 0u) {
                mid[ulong(slot) * p.inter + r1] = half(ops_moe_act(g1, u1, p.act_mode, p.gate_cap, p.up_cap));
            }
        }
        return;
    }

    for (uint pair = 0u; pair < 2u; ++pair) {
        uint r0 = base_row + pair * 8u + sg * 2u;
        uint r1 = r0 + 1u;
        if (r0 >= p.inter) break;
        bool v1 = r1 < p.inter;
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;

        if (p.fmt == 0u) {
            device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
            device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
            ulong wb = ulong(p.inter) * (cols >> 1);
            uint r_stride = cols >> 1;
            uint s_stride = cols >> 4;
            device const uint2 *gw0 = reinterpret_cast<device const uint2 *>(gb + ulong(r0) * r_stride);
            device const uint2 *gw1 = v1 ? reinterpret_cast<device const uint2 *>(gb + ulong(r1) * r_stride) : gw0;
            device const uchar *gs0 = gb + wb + ulong(r0) * s_stride;
            device const uchar *gs1 = v1 ? (gb + wb + ulong(r1) * s_stride) : gs0;
            device const uint2 *uw0 = reinterpret_cast<device const uint2 *>(ub + ulong(r0) * r_stride);
            device const uint2 *uw1 = v1 ? reinterpret_cast<device const uint2 *>(ub + ulong(r1) * r_stride) : uw0;
            device const uchar *us0 = ub + wb + ulong(r0) * s_stride;
            device const uchar *us1 = v1 ? (ub + wb + ulong(r1) * s_stride) : us0;
            for (uint g = lane; g < s_stride; g += 32u) {
                uint xo = g * 4u;
                half4 a0 = use_tg ? xh4[xo + 0u] : half4(x4[xo + 0u] * (do_norm ? (g4[xo + 0u] * inv_rms) : float4(1.0f)));
                half4 a1 = use_tg ? xh4[xo + 1u] : half4(x4[xo + 1u] * (do_norm ? (g4[xo + 1u] * inv_rms) : float4(1.0f)));
                half4 a2 = use_tg ? xh4[xo + 2u] : half4(x4[xo + 2u] * (do_norm ? (g4[xo + 2u] * inv_rms) : float4(1.0f)));
                half4 a3 = use_tg ? xh4[xo + 3u] : half4(x4[xo + 3u] * (do_norm ? (g4[xo + 3u] * inv_rms) : float4(1.0f)));
                uint2 gp0 = gw0[g];
                uint2 up0 = uw0[g];
                half dg0 = dot(quant_decode_fp4_u16(ushort(gp0.x & 0xFFFFu)), a0)
                         + dot(quant_decode_fp4_u16(ushort(gp0.x >> 16)),    a1)
                         + dot(quant_decode_fp4_u16(ushort(gp0.y & 0xFFFFu)), a2)
                         + dot(quant_decode_fp4_u16(ushort(gp0.y >> 16)),    a3);
                half du0 = dot(quant_decode_fp4_u16(ushort(up0.x & 0xFFFFu)), a0)
                         + dot(quant_decode_fp4_u16(ushort(up0.x >> 16)),    a1)
                         + dot(quant_decode_fp4_u16(ushort(up0.y & 0xFFFFu)), a2)
                         + dot(quant_decode_fp4_u16(ushort(up0.y >> 16)),    a3);
                ag0 = fma(float(dg0), float(kQuantFp8E4M3[gs0[g]]), ag0);
                au0 = fma(float(du0), float(kQuantFp8E4M3[us0[g]]), au0);
                if (v1) {
                    uint2 gp1 = gw1[g];
                    uint2 up1 = uw1[g];
                    half dg1 = dot(quant_decode_fp4_u16(ushort(gp1.x & 0xFFFFu)), a0)
                             + dot(quant_decode_fp4_u16(ushort(gp1.x >> 16)),    a1)
                             + dot(quant_decode_fp4_u16(ushort(gp1.y & 0xFFFFu)), a2)
                             + dot(quant_decode_fp4_u16(ushort(gp1.y >> 16)),    a3);
                    half du1 = dot(quant_decode_fp4_u16(ushort(up1.x & 0xFFFFu)), a0)
                             + dot(quant_decode_fp4_u16(ushort(up1.x >> 16)),    a1)
                             + dot(quant_decode_fp4_u16(ushort(up1.y & 0xFFFFu)), a2)
                             + dot(quant_decode_fp4_u16(ushort(up1.y >> 16)),    a3);
                    ag1 = fma(float(dg1), float(kQuantFp8E4M3[gs1[g]]), ag1);
                    au1 = fma(float(du1), float(kQuantFp8E4M3[us1[g]]), au1);
                }
            }
        } else if (p.fmt == 1u) {
            device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
            device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
            ulong wb = ulong(p.inter) * cols;
            uint s_stride = cols >> 5;
            device const uint4 *gw0 = reinterpret_cast<device const uint4 *>(gb + ulong(r0) * cols);
            device const uint4 *gw1 = v1 ? reinterpret_cast<device const uint4 *>(gb + ulong(r1) * cols) : gw0;
            device const uchar *gs0 = gb + wb + ulong(r0) * s_stride;
            device const uchar *gs1 = v1 ? (gb + wb + ulong(r1) * s_stride) : gs0;
            device const uint4 *uw0 = reinterpret_cast<device const uint4 *>(ub + ulong(r0) * cols);
            device const uint4 *uw1 = v1 ? reinterpret_cast<device const uint4 *>(ub + ulong(r1) * cols) : uw0;
            device const uchar *us0 = ub + wb + ulong(r0) * s_stride;
            device const uchar *us1 = v1 ? (ub + wb + ulong(r1) * s_stride) : us0;
            for (uint g = lane; g < s_stride; g += 32u) {
                uint ge0 = uint(gs0[g]), ue0 = uint(us0[g]);
                float gsc0 = (ge0 == 0u) ? 5.8774718e-39f : as_type<float>(ge0 << 23);
                float usc0 = (ue0 == 0u) ? 5.8774718e-39f : as_type<float>(ue0 << 23);
                half dg0 = 0.0h, du0 = 0.0h, dg1 = 0.0h, du1 = 0.0h;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 2u; ++j) {
                    uint xo = g * 8u + j * 4u;
                    half4 a0 = use_tg ? xh4[xo + 0u] : half4(x4[xo + 0u]);
                    half4 a1 = use_tg ? xh4[xo + 1u] : half4(x4[xo + 1u]);
                    half4 a2 = use_tg ? xh4[xo + 2u] : half4(x4[xo + 2u]);
                    half4 a3 = use_tg ? xh4[xo + 3u] : half4(x4[xo + 3u]);
                    uint4 gp0 = gw0[g * 2u + j];
                    uint4 up0 = uw0[g * 2u + j];
                    dg0 += dot(quant_decode_fp8_u32(gp0.x), a0) + dot(quant_decode_fp8_u32(gp0.y), a1)
                         + dot(quant_decode_fp8_u32(gp0.z), a2) + dot(quant_decode_fp8_u32(gp0.w), a3);
                    du0 += dot(quant_decode_fp8_u32(up0.x), a0) + dot(quant_decode_fp8_u32(up0.y), a1)
                         + dot(quant_decode_fp8_u32(up0.z), a2) + dot(quant_decode_fp8_u32(up0.w), a3);
                    if (v1) {
                        uint4 gp1 = gw1[g * 2u + j];
                        uint4 up1 = uw1[g * 2u + j];
                        dg1 += dot(quant_decode_fp8_u32(gp1.x), a0) + dot(quant_decode_fp8_u32(gp1.y), a1)
                             + dot(quant_decode_fp8_u32(gp1.z), a2) + dot(quant_decode_fp8_u32(gp1.w), a3);
                        du1 += dot(quant_decode_fp8_u32(up1.x), a0) + dot(quant_decode_fp8_u32(up1.y), a1)
                             + dot(quant_decode_fp8_u32(up1.z), a2) + dot(quant_decode_fp8_u32(up1.w), a3);
                    }
                }
                ag0 = fma(float(dg0), gsc0, ag0);
                au0 = fma(float(du0), usc0, au0);
                if (v1) {
                    uint ge1 = uint(gs1[g]), ue1 = uint(us1[g]);
                    float gsc1 = (ge1 == 0u) ? 5.8774718e-39f : as_type<float>(ge1 << 23);
                    float usc1 = (ue1 == 0u) ? 5.8774718e-39f : as_type<float>(ue1 << 23);
                    ag1 = fma(float(dg1), gsc1, ag1);
                    au1 = fma(float(du1), usc1, au1);
                }
            }
        } else if (use_tg && (cols & 63u) == 0u) {
            device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
            device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
            ulong wb = ulong(p.inter) * (cols >> 1);
            ulong sb = ulong(p.inter) * (cols >> 6) * 2u;
            uint w_st = cols >> 3;
            uint g_st = cols >> 6;
            device const uint *gw0 = reinterpret_cast<device const uint *>(gb) + ulong(r0) * w_st;
            device const uint *gw1 = v1 ? (reinterpret_cast<device const uint *>(gb) + ulong(r1) * w_st) : gw0;
            device const uint *uw0 = reinterpret_cast<device const uint *>(ub) + ulong(r0) * w_st;
            device const uint *uw1 = v1 ? (reinterpret_cast<device const uint *>(ub) + ulong(r1) * w_st) : uw0;
            device const ushort *gs0 = reinterpret_cast<device const ushort *>(gb + wb) + ulong(r0) * g_st;
            device const ushort *gs1 = v1 ? (reinterpret_cast<device const ushort *>(gb + wb) + ulong(r1) * g_st) : gs0;
            device const ushort *gb0 = reinterpret_cast<device const ushort *>(gb + wb + sb) + ulong(r0) * g_st;
            device const ushort *gb1 = v1 ? (reinterpret_cast<device const ushort *>(gb + wb + sb) + ulong(r1) * g_st) : gb0;
            device const ushort *us0 = reinterpret_cast<device const ushort *>(ub + wb) + ulong(r0) * g_st;
            device const ushort *us1 = v1 ? (reinterpret_cast<device const ushort *>(ub + wb) + ulong(r1) * g_st) : us0;
            device const ushort *ub0 = reinterpret_cast<device const ushort *>(ub + wb + sb) + ulong(r0) * g_st;
            device const ushort *ub1 = v1 ? (reinterpret_cast<device const ushort *>(ub + wb + sb) + ulong(r1) * g_st) : ub0;
            uint lane_in_g = lane & 7u;
            uint g_in_iter = lane >> 3;
            for (uint col = 0u; col < cols; col += 256u) {
                uint wi = (col >> 3) + lane;
                if (wi < w_st) {
                    uint gi = (col >> 6) + g_in_iter;
                    half4 xa = xh4[wi * 2u], xb = xh4[wi * 2u + 1u];
                    #define GU_AFF_STEP(ACC, WP, SP, BP) do { \
                        uint pw = (WP)[wi]; \
                        half4 na = half4(pw & 15u, (pw >> 4) & 15u, (pw >> 8) & 15u, (pw >> 12) & 15u); \
                        half4 nb = half4((pw >> 16) & 15u, (pw >> 20) & 15u, (pw >> 24) & 15u, pw >> 28); \
                        (ACC) = fma(float(dot(na, xa) + dot(nb, xb)), unpack_bf16_1((SP)[gi]), (ACC)); \
                        if (lane_in_g == 0u) (ACC) = fma(x_gsum[gi], unpack_bf16_1((BP)[gi]), (ACC)); \
                    } while (0)
                    GU_AFF_STEP(ag0, gw0, gs0, gb0);
                    GU_AFF_STEP(au0, uw0, us0, ub0);
                    if (v1) {
                        GU_AFF_STEP(ag1, gw1, gs1, gb1);
                        GU_AFF_STEP(au1, uw1, us1, ub1);
                    }
                    #undef GU_AFF_STEP
                }
            }
        } else {
            device const float *xt = x + ulong(t) * cols;
            float g0 = ops_moe_dot_row(ep.gate_addr, r0, cols, p.inter, p.fmt, xt, lane) * ep.gate_scale2;
            float u0 = ops_moe_dot_row(ep.up_addr,   r0, cols, p.inter, p.fmt, xt, lane) * ep.up_scale2;
            if (lane == 0u) mid[ulong(slot) * p.inter + r0] = half(ops_moe_act(g0, u0, p.act_mode, p.gate_cap, p.up_cap));
            if (v1) {
                float g1 = ops_moe_dot_row(ep.gate_addr, r1, cols, p.inter, p.fmt, xt, lane) * ep.gate_scale2;
                float u1 = ops_moe_dot_row(ep.up_addr,   r1, cols, p.inter, p.fmt, xt, lane) * ep.up_scale2;
                if (lane == 0u) mid[ulong(slot) * p.inter + r1] = half(ops_moe_act(g1, u1, p.act_mode, p.gate_cap, p.up_cap));
            }
            continue;
        }
        float g0 = simd_sum(ag0) * ep.gate_scale2;
        float u0 = simd_sum(au0) * ep.up_scale2;
        if (lane == 0u) {
            mid[ulong(slot) * p.inter + r0] = half(ops_moe_act(g0, u0, p.act_mode, p.gate_cap, p.up_cap));
        }
        if (v1) {
            float g1 = simd_sum(ag1) * ep.gate_scale2;
            float u1 = simd_sum(au1) * ep.up_scale2;
            if (lane == 0u) {
                mid[ulong(slot) * p.inter + r1] = half(ops_moe_act(g1, u1, p.act_mode, p.gate_cap, p.up_cap));
            }
        }
    }
}

// High-BW decode routed MoE down_proj + weighted combine (v2):
// - 4 consecutive rows/TG x `top_k` SIMDs, 2x software-pipelined weight prefetch
// - Parallel 4-row sg==0 butterfly reduction
// - Optional fused static k=4 mlp_sconv + residual add epilogue (eliminates 48 launches + 48 barriers!)
// Grid: ((hidden + 3) / 4, count, 1), TG = top_k * 32.
kernel void ops_moe_down_combine_par(device const half *mid [[buffer(0)]],
                                     device const uint *top_ids [[buffer(1)]],
                                     device const float *top_wts [[buffer(2)]],
                                     device const OpsMoePlanePtr *planes [[buffer(3)]],
                                     device float *out [[buffer(4)]],
                                     constant OpsMoeParams &p [[buffer(5)]],
                                     device const float *conv_w [[buffer(6)]],
                                     device float *conv_state [[buffer(7)]],
                                     device const float *resid [[buffer(8)]],
                                     uint2 tgid [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[4][8];
    uint r0 = tgid.x * 4u;
    uint t = tgid.y;
    if (r0 >= p.hidden || t >= p.count || sg >= p.top_k) return;
    uint n_rows = min(4u, p.hidden - r0);
    ulong slot = ulong(t) * p.top_k + sg;
    uint eid = top_ids[slot];
    float scale_out = top_wts[slot];
    OpsMoePlanePtr ep = planes[eid];
    scale_out *= ep.down_scale2;
    uint cols = p.inter;
    device const half4 *m4 = reinterpret_cast<device const half4 *>(mid + slot * cols);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (p.fmt == 0u || p.fmt == 1u) {
        // 16-lane 128B/256B coalesced NVFP4 & MXFP8 path: matches 16-lane s2/s4/s16 bit-for-bit (0.000e0)!
        uint sub_sg = lane >> 4;
        uint sub_lane = lane & 15u;
        uint rr0 = r0 + sub_sg * 2u;
        uint rr1 = rr0 + 1u;
        bool v0 = rr0 < p.hidden;
        bool v1 = rr1 < p.hidden;
        if (v0) {
            device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
            ulong wb = (p.fmt == 0u) ? (ulong(p.hidden) * (cols >> 1)) : (ulong(p.hidden) * cols);
            uint s_stride = cols >> 4;
            device const uint4 *m128 = reinterpret_cast<device const uint4 *>(mid + slot * cols);
            for (uint g = sub_lane; g < s_stride; g += 16u) {
                uint4 p0 = m128[g * 2u + 0u];
                uint4 p1 = m128[g * 2u + 1u];
                half4 x0 = as_type<half4>(p0.xy), x1 = as_type<half4>(p0.zw);
                half4 x2 = as_type<half4>(p1.xy), x3 = as_type<half4>(p1.zw);
                half4 w0, w1, w2, w3; float sc;
                if (p.fmt == 0u) {
                    ops_moe_load_16w<0>(db, wb, rr0, cols, g, w0, w1, w2, w3, sc);
                    a0 = fma(float(half(dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3))), sc, a0);
                    if (v1) {
                        ops_moe_load_16w<0>(db, wb, rr1, cols, g, w0, w1, w2, w3, sc);
                        a1 = fma(float(half(dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3))), sc, a1);
                    }
                } else {
                    ops_moe_load_16w<1>(db, wb, rr0, cols, g, w0, w1, w2, w3, sc);
                    a0 = fma(float(half(dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3))), sc, a0);
                    if (v1) {
                        ops_moe_load_16w<1>(db, wb, rr1, cols, g, w0, w1, w2, w3, sc);
                        a1 = fma(float(half(dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3))), sc, a1);
                    }
                }
            }
        }
        a0 = ops_half_simd_sum(a0) * scale_out;
        if (v1) a1 = ops_half_simd_sum(a1) * scale_out;
        if (sub_lane == 0u) {
            partials[sub_sg * 2u + 0u][sg] = a0;
            partials[sub_sg * 2u + 1u][sg] = a1;
        }
    } else {
        device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
        ulong wb = ulong(p.hidden) * (cols >> 1);
        ulong sb = ulong(p.hidden) * (cols >> 6) * 2u;
        uint w_st = cols >> 3;
        uint g_st = cols >> 6;
        device const uint *w0 = reinterpret_cast<device const uint *>(db) + ulong(r0 + 0u) * w_st;
        device const uint *w1 = (n_rows > 1u) ? (reinterpret_cast<device const uint *>(db) + ulong(r0 + 1u) * w_st) : w0;
        device const uint *w2 = (n_rows > 2u) ? (reinterpret_cast<device const uint *>(db) + ulong(r0 + 2u) * w_st) : w0;
        device const uint *w3 = (n_rows > 3u) ? (reinterpret_cast<device const uint *>(db) + ulong(r0 + 3u) * w_st) : w0;
        device const ushort *sc_all = reinterpret_cast<device const ushort *>(db + wb);
        device const ushort *bi_all = reinterpret_cast<device const ushort *>(db + wb + sb);
        for (uint col = 0u; col < cols; col += 256u) {
            uint wi = (col >> 3) + lane;
            if (wi < w_st) {
                uint gi = (col >> 6) + (lane >> 3);
                half4 xa = m4[wi * 2u], xb = m4[wi * 2u + 1u];
                #define DN4_AFF(ACC, WP, RIDX) do { \
                    uint pw = (WP)[wi]; \
                    float sc = unpack_bf16_1(sc_all[ulong(RIDX) * g_st + gi]); \
                    float bi = unpack_bf16_1(bi_all[ulong(RIDX) * g_st + gi]); \
                    half4 wa = half4(pw & 15u, (pw >> 4) & 15u, (pw >> 8) & 15u, (pw >> 12) & 15u) * half(sc) + half(bi); \
                    half4 wb4 = half4((pw >> 16) & 15u, (pw >> 20) & 15u, (pw >> 24) & 15u, pw >> 28) * half(sc) + half(bi); \
                    (ACC) += float(dot(wa, xa) + dot(wb4, xb)); \
                } while (0)
                DN4_AFF(a0, w0, r0 + 0u);
                if (n_rows > 1u) { DN4_AFF(a1, w1, r0 + 1u); }
                if (n_rows > 2u) { DN4_AFF(a2, w2, r0 + 2u); }
                if (n_rows > 3u) { DN4_AFF(a3, w3, r0 + 3u); }
                #undef DN4_AFF
            }
        }
    }

    if (p.fmt > 1u) {
        a0 = simd_sum(a0) * scale_out;
        if (n_rows > 1u) a1 = simd_sum(a1) * scale_out;
        if (n_rows > 2u) a2 = simd_sum(a2) * scale_out;
        if (n_rows > 3u) a3 = simd_sum(a3) * scale_out;
        if (lane == 0u) {
            partials[0][sg] = a0;
            partials[1][sg] = a1;
            partials[2][sg] = a2;
            partials[3][sg] = a3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint r = lane >> 3;
        uint k = lane & 7u;
        float v = (r < n_rows && k < p.top_k) ? partials[r][k] : 0.0f;
        v += simd_shuffle_xor(v, 4u);
        v += simd_shuffle_xor(v, 2u);
        v += simd_shuffle_xor(v, 1u);
        if (k == 0u && r < n_rows) {
            uint c = r0 + r;
            if ((p.fuse_flags & 2u) != 0u && p.count == 1u) {
                float s0v = conv_state[0u * p.hidden + c];
                float s1v = conv_state[1u * p.hidden + c];
                float s2v = conv_state[2u * p.hidden + c];
                float yv = (conv_w[ulong(c) * 4u + 0u] * s0v + conv_w[ulong(c) * 4u + 1u] * s1v
                          + conv_w[ulong(c) * 4u + 2u] * s2v + conv_w[ulong(c) * 4u + 3u] * v + v) * p.conv_inv_scale;
                if ((p.fuse_flags & 4u) != 0u) yv += resid[c];
                conv_state[0u * p.hidden + c] = s1v;
                conv_state[1u * p.hidden + c] = s2v;
                conv_state[2u * p.hidden + c] = v;
                out[c] = yv;
            } else {
                out[ulong(t) * p.hidden + c] = v;
            }
        }
    }
}

// Fallback decode down_proj + combine for top_k > 8 (reads FP16 `mid`).
kernel void ops_moe_down_combine(device const half *mid [[buffer(0)]],
                                 device const uint *top_ids [[buffer(1)]],
                                 device const float *top_wts [[buffer(2)]],
                                 device const OpsMoePlanePtr *planes [[buffer(3)]],
                                 device float *out [[buffer(4)]],
                                 constant OpsMoeParams &p [[buffer(5)]],
                                 uint2 tgid [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    uint row = tgid.x * 4u + sg;
    uint t = tgid.y;
    if (row >= p.hidden || t >= p.count) return;
    float tot = 0.0f;
    ulong sbase = ulong(t) * p.top_k;
    uint cols = p.inter;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint eid = top_ids[sbase + k];
        float wt = top_wts[sbase + k];
        OpsMoePlanePtr ep = planes[eid];
        device const half4 *m4 = reinterpret_cast<device const half4 *>(mid + (sbase + k) * cols);
        float acc = 0.0f;
        if (p.fmt == 0u) {
            device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
            ulong wb = ulong(p.hidden) * (cols >> 1);
            device const uint2 *dw64 = reinterpret_cast<device const uint2 *>(db + ulong(row) * (cols >> 1));
            device const uchar *ds = db + wb + ulong(row) * (cols >> 4);
            for (uint g = lane; g < (cols >> 4); g += 32u) {
                uint2 pk = dw64[g];
                half d = dot(quant_decode_fp4_u16(ushort(pk.x & 0xFFFFu)), m4[g * 4u + 0u])
                       + dot(quant_decode_fp4_u16(ushort(pk.x >> 16)),    m4[g * 4u + 1u])
                       + dot(quant_decode_fp4_u16(ushort(pk.y & 0xFFFFu)), m4[g * 4u + 2u])
                       + dot(quant_decode_fp4_u16(ushort(pk.y >> 16)),    m4[g * 4u + 3u]);
                acc = fma(float(d), float(kQuantFp8E4M3[ds[g]]), acc);
            }
        } else if (p.fmt == 1u) {
            device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
            ulong wb = ulong(p.hidden) * cols;
            device const uint4 *dw128 = reinterpret_cast<device const uint4 *>(db + ulong(row) * cols);
            device const uchar *ds = db + wb + ulong(row) * (cols >> 5);
            for (uint g = lane; g < (cols >> 5); g += 32u) {
                uint e = uint(ds[g]);
                float sc = (e == 0u) ? 5.8774718e-39f : as_type<float>(e << 23);
                half d = 0.0h;
                for (uint j = 0u; j < 2u; ++j) {
                    uint4 pk = dw128[g * 2u + j];
                    uint mo = g * 8u + j * 4u;
                    d += dot(quant_decode_fp8_u32(pk.x), m4[mo + 0u]) + dot(quant_decode_fp8_u32(pk.y), m4[mo + 1u])
                       + dot(quant_decode_fp8_u32(pk.z), m4[mo + 2u]) + dot(quant_decode_fp8_u32(pk.w), m4[mo + 3u]);
                }
                acc = fma(float(d), sc, acc);
            }
        } else {
            device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
            ulong wb = ulong(p.hidden) * (cols >> 1);
            ulong sb = ulong(p.hidden) * (cols >> 6) * 2u;
            device const uint *w32 = reinterpret_cast<device const uint *>(db + ulong(row) * (cols >> 1));
            device const ushort *sc = reinterpret_cast<device const ushort *>(db + wb) + ulong(row) * (cols >> 6);
            device const ushort *bi = reinterpret_cast<device const ushort *>(db + wb + sb) + ulong(row) * (cols >> 6);
            for (uint col = 0u; col < cols; col += 256u) {
                uint wi = (col >> 3) + lane;
                if (wi < (cols >> 3)) {
                    uint gi = (col >> 6) + (lane >> 3);
                    uint pw = w32[wi];
                    float s = unpack_bf16_1(sc[gi]);
                    float b = unpack_bf16_1(bi[gi]);
                    half4 wa = half4(pw & 15u, (pw >> 4) & 15u, (pw >> 8) & 15u, (pw >> 12) & 15u) * half(s) + half(b);
                    half4 wb4 = half4((pw >> 16) & 15u, (pw >> 20) & 15u, (pw >> 24) & 15u, pw >> 28) * half(s) + half(b);
                    acc += float(dot(wa, m4[wi * 2u]) + dot(wb4, m4[wi * 2u + 1u]));
                }
            }
        }
        tot += simd_sum(acc) * (wt * ep.down_scale2);
    }
    if (lane == 0u) {
        out[ulong(t) * p.hidden + row] = tot;
    }
}

// Grouped batched MoE bucket descriptor for fast prefill (reads each expert weight ONCE across up to 8 tokens/tile).
struct OpsMoeBucket {
    uint expert_id;
    uint start;
    uint len;
    uint pad;
};

// GPU bucket builder (1 TG x 256 threads, n_experts <= 512): enables single-CB resident prefill with ZERO CPU sync!
kernel void ops_moe_build_buckets(device const uint *top_ids [[buffer(0)]],
                                  device uint *sorted_slots [[buffer(1)]],
                                  device OpsMoeBucket *buckets [[buffer(2)]],
                                  device uint *bucket_meta [[buffer(3)]],
                                  constant OpsMoeParams &p [[buffer(4)]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint offsets[512];
    uint n_exp = min(p.n_experts, 512u);
    uint n_slots = p.count * p.top_k;
    for (uint e = tid; e < n_exp; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tid; s < n_slots; s += 256u) {
        uint eid = top_ids[s];
        if (eid < n_exp) {
            atomic_fetch_add_explicit(&counts[eid], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint cur = 0u;
        uint tm = (p.tile_m > 0u) ? p.tile_m : 8u;
        if (tm == 64u) {
            // 3-tier bucket ordering for zero-waste NAX MoE: [len 33..64 | len 17..32 | len 1..16]
            uint nb64 = 0u, nb32 = 0u, nb16 = 0u;
            for (uint e = 0u; e < n_exp; ++e) {
                uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                atomic_store_explicit(&offsets[e], cur, memory_order_relaxed);
                uint off = cur;
                uint rem = c;
                while (rem > 32u) {
                    uint take = min(rem, 64u);
                    buckets[nb64++] = OpsMoeBucket { e, off, take, 0u };
                    off += take;
                    rem -= take;
                }
                cur += c;
            }
            for (uint e = 0u; e < n_exp; ++e) {
                uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                uint rem = c & 63u;
                if (rem > 16u && rem <= 32u) {
                    uint base = atomic_load_explicit(&offsets[e], memory_order_relaxed);
                    buckets[nb64 + nb32] = OpsMoeBucket { e, base + (c - rem), rem, 0u };
                    nb32++;
                }
            }
            for (uint e = 0u; e < n_exp; ++e) {
                uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                uint rem = c & 63u;
                if (rem > 0u && rem <= 16u) {
                    uint base = atomic_load_explicit(&offsets[e], memory_order_relaxed);
                    buckets[nb64 + nb32 + nb16] = OpsMoeBucket { e, base + (c - rem), rem, 0u };
                    nb16++;
                }
            }
            bucket_meta[0] = nb64 + nb32 + nb16;
            bucket_meta[1] = nb64;
            bucket_meta[2] = nb32;
            bucket_meta[3] = nb16;
        } else if (tm == 20u) {
            // 4-tier zero-duplicate-read ordering (count=1..=16):
            // [len 1..2 (s2) | len 3..4 (s4) | len 5..8 (s8) | len 9..16 (s16)]
            // Stored in existing 16-byte bucket_meta[0..3] = {nb_s2, nb_s4, nb_s8, nb_s16}!
            uint nb_s2 = 0u, nb_s4 = 0u, nb_s8 = 0u, nb_s16 = 0u;
            for (uint e = 0u; e < n_exp; ++e) {
                uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                atomic_store_explicit(&offsets[e], cur, memory_order_relaxed);
                uint rem = c & 15u;
                if (rem > 0u && rem <= 2u) {
                    buckets[nb_s2++] = OpsMoeBucket { e, cur + (c - rem), rem, 0u };
                }
                cur += c;
            }
            for (uint e = 0u; e < n_exp; ++e) {
                uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                uint rem = c & 15u;
                if (rem > 2u && rem <= 4u) {
                    uint base = atomic_load_explicit(&offsets[e], memory_order_relaxed);
                    buckets[nb_s2 + nb_s4] = OpsMoeBucket { e, base + (c - rem), rem, 0u };
                    nb_s4++;
                }
            }
            for (uint e = 0u; e < n_exp; ++e) {
                uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                uint rem = c & 15u;
                if (rem > 4u && rem <= 8u) {
                    uint base = atomic_load_explicit(&offsets[e], memory_order_relaxed);
                    buckets[nb_s2 + nb_s4 + nb_s8] = OpsMoeBucket { e, base + (c - rem), rem, 0u };
                    nb_s8++;
                }
            }
            for (uint e = 0u; e < n_exp; ++e) {
                uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                if (c > 8u) {
                    uint off = atomic_load_explicit(&offsets[e], memory_order_relaxed);
                    uint rem = c;
                    while (rem > 8u) {
                        uint take = min(rem, 16u);
                        buckets[nb_s2 + nb_s4 + nb_s8 + nb_s16] = OpsMoeBucket { e, off, take, 0u };
                        nb_s16++;
                        off += take;
                        rem -= take;
                    }
                }
            }
            bucket_meta[0] = nb_s2;
            bucket_meta[1] = nb_s4;
            bucket_meta[2] = nb_s8;
            bucket_meta[3] = nb_s16;
        } else if (tm == 19u) {
            // 3-tier zero-duplicate-read ordering (count=1..=16): [len 1..2 (s2) | len 3..4 (s4) | len 5..16 (s16)]!
            uint nb_s2 = 0u, nb_s4 = 0u, nb_s16 = 0u;
            for (uint e = 0u; e < n_exp; ++e) {
                uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                atomic_store_explicit(&offsets[e], cur, memory_order_relaxed);
                uint rem = c & 15u;
                if (rem > 0u && rem <= 2u) {
                    buckets[nb_s2++] = OpsMoeBucket { e, cur + (c - rem), rem, 0u };
                }
                cur += c;
            }
            for (uint e = 0u; e < n_exp; ++e) {
                uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                uint rem = c & 15u;
                if (rem > 2u && rem <= 4u) {
                    uint base = atomic_load_explicit(&offsets[e], memory_order_relaxed);
                    buckets[nb_s2 + nb_s4] = OpsMoeBucket { e, base + (c - rem), rem, 0u };
                    nb_s4++;
                }
            }
            for (uint e = 0u; e < n_exp; ++e) {
                uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                if (c > 4u) {
                    uint off = atomic_load_explicit(&offsets[e], memory_order_relaxed);
                    uint rem = c;
                    while (rem > 4u) {
                        uint take = min(rem, 16u);
                        buckets[nb_s2 + nb_s4 + nb_s16] = OpsMoeBucket { e, off, take, 0u };
                        nb_s16++;
                        off += take;
                        rem -= take;
                    }
                }
            }
            bucket_meta[0] = nb_s2 + nb_s4 + nb_s16;
            bucket_meta[1] = nb_s2;
            bucket_meta[2] = nb_s4;
            bucket_meta[3] = nb_s16;
        } else if (tm == 18u) {
            // 2-tier SIMT small-batch ordering (Metal 3.2 fallback): [len 1..2 (low-reg s2) | len 3..8 (unrolled reg s8)]!
            uint nb_s2 = 0u, nb_s8 = 0u;
            for (uint e = 0u; e < n_exp; ++e) {
                uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                atomic_store_explicit(&offsets[e], cur, memory_order_relaxed);
                if (c > 0u && c <= 2u) {
                    buckets[nb_s2++] = OpsMoeBucket { e, cur, c, 0u };
                } else if (c > 8u) {
                    uint rem = c & 7u;
                    if (rem > 0u && rem <= 2u) {
                        buckets[nb_s2++] = OpsMoeBucket { e, cur + (c - rem), rem, 0u };
                    }
                }
                cur += c;
            }
            for (uint e = 0u; e < n_exp; ++e) {
                uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                if (c > 2u) {
                    uint off = atomic_load_explicit(&offsets[e], memory_order_relaxed);
                    uint rem = c;
                    while (rem > 2u) {
                        uint take = min(rem, 8u);
                        buckets[nb_s2 + nb_s8] = OpsMoeBucket { e, off, take, 0u };
                        nb_s8++;
                        off += take;
                        rem -= take;
                    }
                }
            }
            bucket_meta[0] = nb_s2 + nb_s8;
            bucket_meta[1] = nb_s2;
            bucket_meta[2] = nb_s8;
            bucket_meta[3] = 0u;
        } else {
            uint nb = 0u;
            for (uint e = 0u; e < n_exp; ++e) {
                uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                atomic_store_explicit(&offsets[e], cur, memory_order_relaxed);
                uint off = cur;
                uint rem = c;
                while (rem > 0u) {
                    uint take = min(rem, tm);
                    buckets[nb++] = OpsMoeBucket { e, off, take, 0u };
                    off += take;
                    rem -= take;
                }
                cur += c;
            }
            bucket_meta[0] = nb;
            bucket_meta[1] = nb;
            bucket_meta[2] = 0u;
            bucket_meta[3] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tid; s < n_slots; s += 256u) {
        uint eid = top_ids[s];
        if (eid < n_exp) {
            uint dst = atomic_fetch_add_explicit(&offsets[eid], 1u, memory_order_relaxed);
            sorted_slots[dst] = s;
            sorted_slots[n_slots + s] = dst;
        }
    }
}

// Fused 1-TG sigmoid top-K router + bucket builder (n_experts <= 128, top_k <= 16, count*top_k <= 256):
// Eliminates a separate ops_moe_route_128 dispatch and full-GPU barrier per MoE layer, while staying
// 100% bit-exact with ops_moe_route_128 (identical 1-SIMD top-K tie-breaking & weight normalization)!
kernel void ops_moe_route_128_buckets(device const float *logits [[buffer(0)]],
                                      device const float *bias [[buffer(1)]],
                                      device uint *top_ids [[buffer(2)]],
                                      device float *top_wts [[buffer(3)]],
                                      device uint *sorted_slots [[buffer(4)]],
                                      device OpsMoeBucket *buckets [[buffer(5)]],
                                      device uint *bucket_meta [[buffer(6)]],
                                      constant OpsMoeParams &p [[buffer(7)]],
                                      constant OpsRouteParams &rp [[buffer(8)]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup atomic_uint counts[128];
    threadgroup atomic_uint offsets[128];
    threadgroup uint tg_top_ids[256];
    uint n_exp = min(rp.n_experts, 128u);
    if (tid < 128u) {
        atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = sg; t < rp.count; t += 8u) {
        ulong lbase = ulong(t) * rp.n_experts;
        float sc[4], bi[4];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint e = j * 32u + lane;
            if (e < n_exp) {
                float s = 1.0f / (1.0f + exp(-logits[lbase + e]));
                sc[j] = s;
                bi[j] = s + ((rp.has_bias != 0u) ? bias[e] : 0.0f);
            } else {
                sc[j] = 0.0f;
                bi[j] = -1e30f;
            }
        }
        ulong obase = ulong(t) * rp.top_k;
        float my_sel_w = 0.0f;
        for (uint k = 0u; k < rp.top_k; ++k) {
            float bv = bi[0];
            uint be = lane;
            float bs = sc[0];
            #pragma clang loop unroll(full)
            for (uint j = 1u; j < 4u; ++j) {
                uint e = j * 32u + lane;
                if (bi[j] > bv || (bi[j] == bv && e < be)) { bv = bi[j]; be = e; bs = sc[j]; }
            }
            for (uint off = 16u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(bv, off);
                uint oe = simd_shuffle_down(be, off);
                float os = simd_shuffle_down(bs, off);
                if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; bs = os; }
            }
            uint win_e = simd_broadcast(be, 0u);
            float win_s = simd_broadcast(bs, 0u);
            if (lane == k) my_sel_w = win_s;
            if (lane == 0u) {
                top_ids[obase + k] = win_e;
                tg_top_ids[obase + k] = win_e;
                atomic_fetch_add_explicit(&counts[win_e], 1u, memory_order_relaxed);
            }
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                if (j * 32u + lane == win_e) bi[j] = -1e30f;
            }
        }
        float wsum = simd_sum(my_sel_w);
        if (lane < rp.top_k) {
            top_wts[obase + lane] = my_sel_w * (rp.route_scale / (wsum + 1e-20f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint cur = 0u;
        uint tm = (p.tile_m > 0u) ? p.tile_m : 16u;
        if (tm == 20u) {
            uint nb_s2 = 0u, nb_s4 = 0u, nb_s8 = 0u, nb_s16 = 0u;
            for (uint e = 0u; e < n_exp; ++e) {
                uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                atomic_store_explicit(&offsets[e], cur, memory_order_relaxed);
                uint rem = c & 15u;
                if (rem > 0u && rem <= 2u) {
                    buckets[nb_s2++] = OpsMoeBucket { e, cur + (c - rem), rem, 0u };
                }
                cur += c;
            }
            for (uint e = 0u; e < n_exp; ++e) {
                uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                uint rem = c & 15u;
                if (rem > 2u && rem <= 4u) {
                    uint base = atomic_load_explicit(&offsets[e], memory_order_relaxed);
                    buckets[nb_s2 + nb_s4] = OpsMoeBucket { e, base + (c - rem), rem, 0u };
                    nb_s4++;
                }
            }
            for (uint e = 0u; e < n_exp; ++e) {
                uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                uint rem = c & 15u;
                if (rem > 4u && rem <= 8u) {
                    uint base = atomic_load_explicit(&offsets[e], memory_order_relaxed);
                    buckets[nb_s2 + nb_s4 + nb_s8] = OpsMoeBucket { e, base + (c - rem), rem, 0u };
                    nb_s8++;
                }
            }
            for (uint e = 0u; e < n_exp; ++e) {
                uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                if (c > 8u) {
                    uint off = atomic_load_explicit(&offsets[e], memory_order_relaxed);
                    uint rem = c;
                    while (rem > 8u) {
                        uint take = min(rem, 16u);
                        buckets[nb_s2 + nb_s4 + nb_s8 + nb_s16] = OpsMoeBucket { e, off, take, 0u };
                        nb_s16++;
                        off += take;
                        rem -= take;
                    }
                }
            }
            bucket_meta[0] = nb_s2;
            bucket_meta[1] = nb_s4;
            bucket_meta[2] = nb_s8;
            bucket_meta[3] = nb_s16;
        } else if (tm == 19u) {
            uint nb_s2 = 0u, nb_s4 = 0u, nb_s16 = 0u;
            for (uint e = 0u; e < n_exp; ++e) {
                uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                atomic_store_explicit(&offsets[e], cur, memory_order_relaxed);
                uint rem = c & 15u;
                if (rem > 0u && rem <= 2u) {
                    buckets[nb_s2++] = OpsMoeBucket { e, cur + (c - rem), rem, 0u };
                }
                cur += c;
            }
            for (uint e = 0u; e < n_exp; ++e) {
                uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                uint rem = c & 15u;
                if (rem > 2u && rem <= 4u) {
                    uint base = atomic_load_explicit(&offsets[e], memory_order_relaxed);
                    buckets[nb_s2 + nb_s4] = OpsMoeBucket { e, base + (c - rem), rem, 0u };
                    nb_s4++;
                }
            }
            for (uint e = 0u; e < n_exp; ++e) {
                uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                if (c > 4u) {
                    uint off = atomic_load_explicit(&offsets[e], memory_order_relaxed);
                    uint rem = c;
                    while (rem > 4u) {
                        uint take = min(rem, 16u);
                        buckets[nb_s2 + nb_s4 + nb_s16] = OpsMoeBucket { e, off, take, 0u };
                        nb_s16++;
                        off += take;
                        rem -= take;
                    }
                }
            }
            bucket_meta[0] = nb_s2 + nb_s4 + nb_s16;
            bucket_meta[1] = nb_s2;
            bucket_meta[2] = nb_s4;
            bucket_meta[3] = nb_s16;
        } else if (tm == 18u) {
            uint nb_s2 = 0u, nb_s8 = 0u;
            for (uint e = 0u; e < n_exp; ++e) {
                uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                atomic_store_explicit(&offsets[e], cur, memory_order_relaxed);
                if (c > 0u && c <= 2u) {
                    buckets[nb_s2++] = OpsMoeBucket { e, cur, c, 0u };
                } else if (c > 8u) {
                    uint rem = c & 7u;
                    if (rem > 0u && rem <= 2u) {
                        buckets[nb_s2++] = OpsMoeBucket { e, cur + (c - rem), rem, 0u };
                    }
                }
                cur += c;
            }
            for (uint e = 0u; e < n_exp; ++e) {
                uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                if (c > 2u) {
                    uint off = atomic_load_explicit(&offsets[e], memory_order_relaxed);
                    uint rem = c;
                    while (rem > 2u) {
                        uint take = min(rem, 8u);
                        buckets[nb_s2 + nb_s8] = OpsMoeBucket { e, off, take, 0u };
                        nb_s8++;
                        off += take;
                        rem -= take;
                    }
                }
            }
            bucket_meta[0] = nb_s2 + nb_s8;
            bucket_meta[1] = nb_s2;
            bucket_meta[2] = nb_s8;
            bucket_meta[3] = 0u;
        } else {
            uint nb = 0u;
            for (uint e = 0u; e < n_exp; ++e) {
                uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
                atomic_store_explicit(&offsets[e], cur, memory_order_relaxed);
                uint off = cur;
                uint rem = c;
                while (rem > 0u) {
                    uint take = min(rem, tm);
                    buckets[nb++] = OpsMoeBucket { e, off, take, 0u };
                    off += take;
                    rem -= take;
                }
                cur += c;
            }
            bucket_meta[0] = nb;
            bucket_meta[1] = nb;
            bucket_meta[2] = 0u;
            bucket_meta[3] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_slots = rp.count * rp.top_k;
    for (uint s = tid; s < n_slots; s += 256u) {
        uint eid = tg_top_ids[s];
        if (eid < n_exp) {
            uint dst = atomic_fetch_add_explicit(&offsets[eid], 1u, memory_order_relaxed);
            sorted_slots[dst] = s;
            sorted_slots[n_slots + s] = dst;
        }
    }
}

// Pre-convert x[0..count, hidden] (+ optional deterministic 128-thread RMSNorm matching ops_moe_gate_up_act)
// into compact FP16 x_h[count, hidden] once before grouped small-batch MoE (count = 2..=8).
// Grid: (count, 1, 1), TG = 128 (4 SIMDs).
kernel void ops_moe_prep_x_half(device const float *x [[buffer(0)]],
                                device const float *gamma [[buffer(1)]],
                                device half *x_h [[buffer(2)]],
                                constant OpsMoeParams &p [[buffer(3)]],
                                uint t [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm_sq[4];
    if (t >= p.count) return;
    uint cols = p.hidden;
    uint cols4 = cols >> 2;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x + ulong(t) * cols);
    device const float4 *g4 = reinterpret_cast<device const float4 *>(gamma);
    device half4 *xh4 = reinterpret_cast<device half4 *>(x_h + ulong(t) * cols);
    bool do_norm = (p.fuse_flags & 1u) != 0u;
    float inv_rms = 1.0f;
    if (do_norm) {
        float sq = 0.0f;
        for (uint j = tid; j < cols4; j += 128u) {
            float4 v = x4[j];
            sq += dot(v, v);
        }
        sq = simd_sum(sq);
        if (lane == 0u) sm_sq[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 4u ? sm_sq[lane] : 0.0f);
            if (lane == 0u) sm_sq[0] = rsqrt(tot / float(cols) + p.norm_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_rms = sm_sq[0];
    }
    for (uint j = tid; j < cols4; j += 128u) {
        float4 v = x4[j];
        if (do_norm) v *= g4[j] * inv_rms;
        xh4[j] = half4(v);
    }
}

// Batched grouped MoE gate+up+act (16 rows/TG = 4 rows/SIMD, 4x fewer TGs, zero stack spill!).
// Specializes n == 1 and n == 2 (85% of small-batch buckets) with 2-row ILP & zero branches!
// When (p.fuse_flags & 128u) != 0, buffer(0) is pre-converted FP16 `x_h[count, hidden]` matching `ops_moe_gate_up_act` bit-for-bit!
kernel void ops_moe_grouped_gate_up(device const uchar *x_raw [[buffer(0)]],
                                    device const uint *sorted_slots [[buffer(1)]],
                                    device const OpsMoeBucket *buckets [[buffer(2)]],
                                    device const OpsMoePlanePtr *planes [[buffer(3)]],
                                    device half *mid [[buffer(4)]],
                                    constant OpsMoeParams &p [[buffer(5)]],
                                    device const uint *bucket_meta [[buffer(6)]],
                                    uint2 tgid [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
    uint n_bkts = (p.fixed_buckets > 0u) ? p.fixed_buckets : bucket_meta[0];
    if (tgid.y >= n_bkts) return;
    uint base_row = tgid.x * 16u + sg * 4u;
    if (base_row >= p.inter) return;
    OpsMoeBucket bk = buckets[tgid.y];
    uint n = min(bk.len, 8u);
    if (n == 0u) return;
    OpsMoePlanePtr ep = planes[bk.expert_id];

    uint cols = p.hidden;
    uint cols4 = cols >> 2;
    bool x_is_f16 = (p.fuse_flags & 128u) != 0u;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x_raw);
    device const half4 *xh4 = reinterpret_cast<device const half4 *>(x_raw);

    // Fast 2-row ILP path for n == 1 (~60% of small-batch buckets): 0 branches, 2x fewer x loads!
    if (n == 1u && p.fmt <= 1u) {
        uint s0 = sorted_slots[bk.start];
        ulong b0 = ulong(s0 / p.top_k) * cols4;
        device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
        device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
        for (uint pair = 0u; pair < 2u; ++pair) {
            uint r0 = base_row + pair * 2u;
            uint r1 = r0 + 1u;
            if (r0 >= p.inter) break;
            bool v1 = r1 < p.inter;
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            if (p.fmt == 0u) {
                ulong wb = ulong(p.inter) * (cols >> 1);
                uint rs = cols >> 1, ss = cols >> 4;
                device const uint2 *gw0 = reinterpret_cast<device const uint2 *>(gb + ulong(r0) * rs);
                device const uint2 *gw1 = v1 ? reinterpret_cast<device const uint2 *>(gb + ulong(r1) * rs) : gw0;
                device const uchar *gs0 = gb + wb + ulong(r0) * ss;
                device const uchar *gs1 = v1 ? (gb + wb + ulong(r1) * ss) : gs0;
                device const uint2 *uw0 = reinterpret_cast<device const uint2 *>(ub + ulong(r0) * rs);
                device const uint2 *uw1 = v1 ? reinterpret_cast<device const uint2 *>(ub + ulong(r1) * rs) : uw0;
                device const uchar *us0 = ub + wb + ulong(r0) * ss;
                device const uchar *us1 = v1 ? (ub + wb + ulong(r1) * ss) : us0;
                for (uint g = lane; g < ss; g += 32u) {
                    uint xo = g * 4u;
                    half4 a0 = x_is_f16 ? xh4[b0 + xo + 0u] : half4(x4[b0 + xo + 0u]);
                    half4 a1 = x_is_f16 ? xh4[b0 + xo + 1u] : half4(x4[b0 + xo + 1u]);
                    half4 a2 = x_is_f16 ? xh4[b0 + xo + 2u] : half4(x4[b0 + xo + 2u]);
                    half4 a3 = x_is_f16 ? xh4[b0 + xo + 3u] : half4(x4[b0 + xo + 3u]);
                    uint2 gp0 = gw0[g], up0 = uw0[g];
                    half dg0 = dot(quant_decode_fp4_u16(ushort(gp0.x & 0xFFFFu)), a0)
                             + dot(quant_decode_fp4_u16(ushort(gp0.x >> 16)),    a1)
                             + dot(quant_decode_fp4_u16(ushort(gp0.y & 0xFFFFu)), a2)
                             + dot(quant_decode_fp4_u16(ushort(gp0.y >> 16)),    a3);
                    half du0 = dot(quant_decode_fp4_u16(ushort(up0.x & 0xFFFFu)), a0)
                             + dot(quant_decode_fp4_u16(ushort(up0.x >> 16)),    a1)
                             + dot(quant_decode_fp4_u16(ushort(up0.y & 0xFFFFu)), a2)
                             + dot(quant_decode_fp4_u16(ushort(up0.y >> 16)),    a3);
                    ag0 = fma(float(dg0), float(kQuantFp8E4M3[gs0[g]]), ag0);
                    au0 = fma(float(du0), float(kQuantFp8E4M3[us0[g]]), au0);
                    if (v1) {
                        uint2 gp1 = gw1[g], up1 = uw1[g];
                        half dg1 = dot(quant_decode_fp4_u16(ushort(gp1.x & 0xFFFFu)), a0)
                                 + dot(quant_decode_fp4_u16(ushort(gp1.x >> 16)),    a1)
                                 + dot(quant_decode_fp4_u16(ushort(gp1.y & 0xFFFFu)), a2)
                                 + dot(quant_decode_fp4_u16(ushort(gp1.y >> 16)),    a3);
                        half du1 = dot(quant_decode_fp4_u16(ushort(up1.x & 0xFFFFu)), a0)
                                 + dot(quant_decode_fp4_u16(ushort(up1.x >> 16)),    a1)
                                 + dot(quant_decode_fp4_u16(ushort(up1.y & 0xFFFFu)), a2)
                                 + dot(quant_decode_fp4_u16(ushort(up1.y >> 16)),    a3);
                        ag1 = fma(float(dg1), float(kQuantFp8E4M3[gs1[g]]), ag1);
                        au1 = fma(float(du1), float(kQuantFp8E4M3[us1[g]]), au1);
                    }
                }
            } else {
                ulong wb = ulong(p.inter) * cols;
                uint ss = cols >> 5;
                device const uint4 *gw0 = reinterpret_cast<device const uint4 *>(gb + ulong(r0) * cols);
                device const uint4 *gw1 = v1 ? reinterpret_cast<device const uint4 *>(gb + ulong(r1) * cols) : gw0;
                device const uchar *gs0 = gb + wb + ulong(r0) * ss;
                device const uchar *gs1 = v1 ? (gb + wb + ulong(r1) * ss) : gs0;
                device const uint4 *uw0 = reinterpret_cast<device const uint4 *>(ub + ulong(r0) * cols);
                device const uint4 *uw1 = v1 ? reinterpret_cast<device const uint4 *>(ub + ulong(r1) * cols) : uw0;
                device const uchar *us0 = ub + wb + ulong(r0) * ss;
                device const uchar *us1 = v1 ? (ub + wb + ulong(r1) * ss) : us0;
                for (uint g = lane; g < ss; g += 32u) {
                    uint ge0 = uint(gs0[g]), ue0 = uint(us0[g]);
                    float gsc0 = (ge0 == 0u) ? 5.8774718e-39f : as_type<float>(ge0 << 23);
                    float usc0 = (ue0 == 0u) ? 5.8774718e-39f : as_type<float>(ue0 << 23);
                    half dg0 = 0.0h, du0 = 0.0h, dg1 = 0.0h, du1 = 0.0h;
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 2u; ++j) {
                        uint xo = g * 8u + j * 4u;
                        half4 a0 = x_is_f16 ? xh4[b0 + xo + 0u] : half4(x4[b0 + xo + 0u]);
                        half4 a1 = x_is_f16 ? xh4[b0 + xo + 1u] : half4(x4[b0 + xo + 1u]);
                        half4 a2 = x_is_f16 ? xh4[b0 + xo + 2u] : half4(x4[b0 + xo + 2u]);
                        half4 a3 = x_is_f16 ? xh4[b0 + xo + 3u] : half4(x4[b0 + xo + 3u]);
                        uint4 gp0 = gw0[g * 2u + j], up0 = uw0[g * 2u + j];
                        dg0 += dot(quant_decode_fp8_u32(gp0.x), a0) + dot(quant_decode_fp8_u32(gp0.y), a1)
                             + dot(quant_decode_fp8_u32(gp0.z), a2) + dot(quant_decode_fp8_u32(gp0.w), a3);
                        du0 += dot(quant_decode_fp8_u32(up0.x), a0) + dot(quant_decode_fp8_u32(up0.y), a1)
                             + dot(quant_decode_fp8_u32(up0.z), a2) + dot(quant_decode_fp8_u32(up0.w), a3);
                        if (v1) {
                            uint4 gp1 = gw1[g * 2u + j], up1 = uw1[g * 2u + j];
                            dg1 += dot(quant_decode_fp8_u32(gp1.x), a0) + dot(quant_decode_fp8_u32(gp1.y), a1)
                                 + dot(quant_decode_fp8_u32(gp1.z), a2) + dot(quant_decode_fp8_u32(gp1.w), a3);
                            du1 += dot(quant_decode_fp8_u32(up1.x), a0) + dot(quant_decode_fp8_u32(up1.y), a1)
                                 + dot(quant_decode_fp8_u32(up1.z), a2) + dot(quant_decode_fp8_u32(up1.w), a3);
                        }
                    }
                    ag0 = fma(float(dg0), gsc0, ag0); au0 = fma(float(du0), usc0, au0);
                    if (v1) {
                        uint ge1 = uint(gs1[g]), ue1 = uint(us1[g]);
                        float gsc1 = (ge1 == 0u) ? 5.8774718e-39f : as_type<float>(ge1 << 23);
                        float usc1 = (ue1 == 0u) ? 5.8774718e-39f : as_type<float>(ue1 << 23);
                        ag1 = fma(float(dg1), gsc1, ag1); au1 = fma(float(du1), usc1, au1);
                    }
                }
            }
            float g0v = simd_sum(ag0) * ep.gate_scale2;
            float u0v = simd_sum(au0) * ep.up_scale2;
            if (lane == 0u) mid[ulong(s0) * p.inter + r0] = half(ops_moe_act(g0v, u0v, p.act_mode, p.gate_cap, p.up_cap));
            if (v1) {
                float g1v = simd_sum(ag1) * ep.gate_scale2;
                float u1v = simd_sum(au1) * ep.up_scale2;
                if (lane == 0u) mid[ulong(s0) * p.inter + r1] = half(ops_moe_act(g1v, u1v, p.act_mode, p.gate_cap, p.up_cap));
            }
        }
        return;
    }

    uint s0 = sorted_slots[bk.start + 0u];
    uint s1 = (n > 1u) ? sorted_slots[bk.start + 1u] : s0;
    uint s2 = (n > 2u) ? sorted_slots[bk.start + 2u] : s0;
    uint s3 = (n > 3u) ? sorted_slots[bk.start + 3u] : s0;
    uint s4 = (n > 4u) ? sorted_slots[bk.start + 4u] : s0;
    uint s5 = (n > 5u) ? sorted_slots[bk.start + 5u] : s0;
    uint s6 = (n > 6u) ? sorted_slots[bk.start + 6u] : s0;
    uint s7 = (n > 7u) ? sorted_slots[bk.start + 7u] : s0;
    ulong b0 = ulong(s0 / p.top_k) * cols4;
    ulong b1 = ulong(s1 / p.top_k) * cols4;
    ulong b2 = ulong(s2 / p.top_k) * cols4;
    ulong b3 = ulong(s3 / p.top_k) * cols4;
    ulong b4 = ulong(s4 / p.top_k) * cols4;
    ulong b5 = ulong(s5 / p.top_k) * cols4;
    ulong b6 = ulong(s6 / p.top_k) * cols4;
    ulong b7 = ulong(s7 / p.top_k) * cols4;

    for (uint ri = 0u; ri < 4u; ++ri) {
        uint row = base_row + ri;
        if (row >= p.inter) break;
        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
        float au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;

        if (p.fmt == 0u) {
            device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
            device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
            ulong wb = ulong(p.inter) * (cols >> 1);
            device const uint2 *gw64 = reinterpret_cast<device const uint2 *>(gb + ulong(row) * (cols >> 1));
            device const uchar *gs = gb + wb + ulong(row) * (cols >> 4);
            device const uint2 *uw64 = reinterpret_cast<device const uint2 *>(ub + ulong(row) * (cols >> 1));
            device const uchar *us = ub + wb + ulong(row) * (cols >> 4);
            for (uint g = lane; g < (cols >> 4); g += 32u) {
                uint2 gp = gw64[g];
                uint2 up = uw64[g];
                float gsc = float(kQuantFp8E4M3[gs[g]]);
                float usc = float(kQuantFp8E4M3[us[g]]);
                half4 gw0 = quant_decode_fp4_u16(ushort(gp.x & 0xFFFFu));
                half4 gw1 = quant_decode_fp4_u16(ushort(gp.x >> 16));
                half4 gw2 = quant_decode_fp4_u16(ushort(gp.y & 0xFFFFu));
                half4 gw3 = quant_decode_fp4_u16(ushort(gp.y >> 16));
                half4 uw0 = quant_decode_fp4_u16(ushort(up.x & 0xFFFFu));
                half4 uw1 = quant_decode_fp4_u16(ushort(up.x >> 16));
                half4 uw2 = quant_decode_fp4_u16(ushort(up.y & 0xFFFFu));
                half4 uw3 = quant_decode_fp4_u16(ushort(up.y >> 16));
                uint xo = g * 4u;
                #define GU_NVFP4_STEP(K, BASE) do { \
                    half4 a0 = x_is_f16 ? xh4[(BASE) + xo + 0u] : half4(x4[(BASE) + xo + 0u]); \
                    half4 a1 = x_is_f16 ? xh4[(BASE) + xo + 1u] : half4(x4[(BASE) + xo + 1u]); \
                    half4 a2 = x_is_f16 ? xh4[(BASE) + xo + 2u] : half4(x4[(BASE) + xo + 2u]); \
                    half4 a3 = x_is_f16 ? xh4[(BASE) + xo + 3u] : half4(x4[(BASE) + xo + 3u]); \
                    half dg = dot(gw0, a0) + dot(gw1, a1) + dot(gw2, a2) + dot(gw3, a3); \
                    half du = dot(uw0, a0) + dot(uw1, a1) + dot(uw2, a2) + dot(uw3, a3); \
                    ag##K = fma(float(dg), gsc, ag##K); \
                    au##K = fma(float(du), usc, au##K); \
                } while (0)
                GU_NVFP4_STEP(0, b0);
                if (n > 1u) { GU_NVFP4_STEP(1, b1); }
                if (n > 2u) { GU_NVFP4_STEP(2, b2); }
                if (n > 3u) { GU_NVFP4_STEP(3, b3); }
                if (n > 4u) { GU_NVFP4_STEP(4, b4); }
                if (n > 5u) { GU_NVFP4_STEP(5, b5); }
                if (n > 6u) { GU_NVFP4_STEP(6, b6); }
                if (n > 7u) { GU_NVFP4_STEP(7, b7); }
                #undef GU_NVFP4_STEP
            }
        } else if (p.fmt == 1u) {
            device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
            device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
            ulong wb = ulong(p.inter) * cols;
            device const uint4 *gw128 = reinterpret_cast<device const uint4 *>(gb + ulong(row) * cols);
            device const uchar *gs = gb + wb + ulong(row) * (cols >> 5);
            device const uint4 *uw128 = reinterpret_cast<device const uint4 *>(ub + ulong(row) * cols);
            device const uchar *us = ub + wb + ulong(row) * (cols >> 5);
            for (uint g = lane; g < (cols >> 5); g += 32u) {
                uint ge = uint(gs[g]), ue = uint(us[g]);
                float gsc = (ge == 0u) ? 5.8774718e-39f : as_type<float>(ge << 23);
                float usc = (ue == 0u) ? 5.8774718e-39f : as_type<float>(ue << 23);
                half dg0 = 0.0h, dg1 = 0.0h, dg2 = 0.0h, dg3 = 0.0h, dg4 = 0.0h, dg5 = 0.0h, dg6 = 0.0h, dg7 = 0.0h;
                half du0 = 0.0h, du1 = 0.0h, du2 = 0.0h, du3 = 0.0h, du4 = 0.0h, du5 = 0.0h, du6 = 0.0h, du7 = 0.0h;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 2u; ++j) {
                    uint4 gp = gw128[g * 2u + j];
                    uint4 up = uw128[g * 2u + j];
                    half4 gw0 = quant_decode_fp8_u32(gp.x), gw1 = quant_decode_fp8_u32(gp.y);
                    half4 gw2 = quant_decode_fp8_u32(gp.z), gw3 = quant_decode_fp8_u32(gp.w);
                    half4 uw0 = quant_decode_fp8_u32(up.x), uw1 = quant_decode_fp8_u32(up.y);
                    half4 uw2 = quant_decode_fp8_u32(up.z), uw3 = quant_decode_fp8_u32(up.w);
                    uint xo = g * 8u + j * 4u;
                    #define GU_MXFP8_STEP(K, BASE) do { \
                        half4 a0 = x_is_f16 ? xh4[(BASE) + xo + 0u] : half4(x4[(BASE) + xo + 0u]); \
                        half4 a1 = x_is_f16 ? xh4[(BASE) + xo + 1u] : half4(x4[(BASE) + xo + 1u]); \
                        half4 a2 = x_is_f16 ? xh4[(BASE) + xo + 2u] : half4(x4[(BASE) + xo + 2u]); \
                        half4 a3 = x_is_f16 ? xh4[(BASE) + xo + 3u] : half4(x4[(BASE) + xo + 3u]); \
                        dg##K += dot(gw0, a0) + dot(gw1, a1) + dot(gw2, a2) + dot(gw3, a3); \
                        du##K += dot(uw0, a0) + dot(uw1, a1) + dot(uw2, a2) + dot(uw3, a3); \
                    } while (0)
                    GU_MXFP8_STEP(0, b0);
                    if (n > 1u) { GU_MXFP8_STEP(1, b1); }
                    if (n > 2u) { GU_MXFP8_STEP(2, b2); }
                    if (n > 3u) { GU_MXFP8_STEP(3, b3); }
                    if (n > 4u) { GU_MXFP8_STEP(4, b4); }
                    if (n > 5u) { GU_MXFP8_STEP(5, b5); }
                    if (n > 6u) { GU_MXFP8_STEP(6, b6); }
                    if (n > 7u) { GU_MXFP8_STEP(7, b7); }
                    #undef GU_MXFP8_STEP
                }
                ag0 = fma(float(dg0), gsc, ag0); au0 = fma(float(du0), usc, au0);
                if (n > 1u) { ag1 = fma(float(dg1), gsc, ag1); au1 = fma(float(du1), usc, au1); }
                if (n > 2u) { ag2 = fma(float(dg2), gsc, ag2); au2 = fma(float(du2), usc, au2); }
                if (n > 3u) { ag3 = fma(float(dg3), gsc, ag3); au3 = fma(float(du3), usc, au3); }
                if (n > 4u) { ag4 = fma(float(dg4), gsc, ag4); au4 = fma(float(du4), usc, au4); }
                if (n > 5u) { ag5 = fma(float(dg5), gsc, ag5); au5 = fma(float(du5), usc, au5); }
                if (n > 6u) { ag6 = fma(float(dg6), gsc, ag6); au6 = fma(float(du6), usc, au6); }
                if (n > 7u) { ag7 = fma(float(dg7), gsc, ag7); au7 = fma(float(du7), usc, au7); }
            }
        } else {
            device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
            device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
            ulong wb = ulong(p.inter) * (cols >> 1);
            ulong sb = ulong(p.inter) * (cols >> 6) * 2u;
            device const uint *gw = reinterpret_cast<device const uint *>(gb + ulong(row) * (cols >> 1));
            device const ushort *gs = reinterpret_cast<device const ushort *>(gb + wb) + ulong(row) * (cols >> 6);
            device const ushort *gbi = reinterpret_cast<device const ushort *>(gb + wb + sb) + ulong(row) * (cols >> 6);
            device const uint *uw = reinterpret_cast<device const uint *>(ub + ulong(row) * (cols >> 1));
            device const ushort *us = reinterpret_cast<device const ushort *>(ub + wb) + ulong(row) * (cols >> 6);
            device const ushort *ubi = reinterpret_cast<device const ushort *>(ub + wb + sb) + ulong(row) * (cols >> 6);
            for (uint col = 0u; col < cols; col += 256u) {
                if (col + lane * 8u < cols) {
                    uint wi = (col >> 3) + lane;
                    uint gi = (col >> 6) + (lane >> 3);
                    uint gp = gw[wi], up = uw[wi];
                    float gsc = unpack_bf16_1(gs[gi]), gbv = unpack_bf16_1(gbi[gi]);
                    float usc = unpack_bf16_1(us[gi]), ubv = unpack_bf16_1(ubi[gi]);
                    float4 gwa = float4(gp & 15u, (gp >> 4) & 15u, (gp >> 8) & 15u, (gp >> 12) & 15u) * gsc + gbv;
                    float4 gwb = float4((gp >> 16) & 15u, (gp >> 20) & 15u, (gp >> 24) & 15u, gp >> 28) * gsc + gbv;
                    float4 uwa = float4(up & 15u, (up >> 4) & 15u, (up >> 8) & 15u, (up >> 12) & 15u) * usc + ubv;
                    float4 uwb = float4((up >> 16) & 15u, (up >> 20) & 15u, (up >> 24) & 15u, up >> 28) * usc + ubv;
                    uint xo = (col >> 2) + lane * 2u;
                    #define GU_AFF_STEP(K, BASE) do { \
                        float4 xa = x_is_f16 ? float4(xh4[(BASE) + xo]) : x4[(BASE) + xo]; \
                        float4 xb4 = x_is_f16 ? float4(xh4[(BASE) + xo + 1u]) : x4[(BASE) + xo + 1u]; \
                        ag##K += dot(gwa, xa) + dot(gwb, xb4); \
                        au##K += dot(uwa, xa) + dot(uwb, xb4); \
                    } while (0)
                    GU_AFF_STEP(0, b0);
                    if (n > 1u) { GU_AFF_STEP(1, b1); }
                    if (n > 2u) { GU_AFF_STEP(2, b2); }
                    if (n > 3u) { GU_AFF_STEP(3, b3); }
                    if (n > 4u) { GU_AFF_STEP(4, b4); }
                    if (n > 5u) { GU_AFF_STEP(5, b5); }
                    if (n > 6u) { GU_AFF_STEP(6, b6); }
                    if (n > 7u) { GU_AFF_STEP(7, b7); }
                    #undef GU_AFF_STEP
                }
            }
        }

        #define GU_STORE(K, SL) do { \
            float gv = simd_sum(ag##K) * ep.gate_scale2; \
            float uv = simd_sum(au##K) * ep.up_scale2; \
            if (lane == 0u) mid[ulong(SL) * p.inter + row] = half(ops_moe_act(gv, uv, p.act_mode, p.gate_cap, p.up_cap)); \
        } while (0)
        GU_STORE(0, s0);
        if (n > 1u) { GU_STORE(1, s1); }
        if (n > 2u) { GU_STORE(2, s2); }
        if (n > 3u) { GU_STORE(3, s3); }
        if (n > 4u) { GU_STORE(4, s4); }
        if (n > 5u) { GU_STORE(5, s5); }
        if (n > 6u) { GU_STORE(6, s6); }
        if (n > 7u) { GU_STORE(7, s7); }
        #undef GU_STORE
    }
}

// Batched grouped MoE down_proj (16 rows/TG = 4 rows/SIMD, 4x fewer TGs, 4-row ILP fast path for n == 1!).
kernel void ops_moe_grouped_down(device const half *mid [[buffer(0)]],
                                 device const uint *sorted_slots [[buffer(1)]],
                                 device const float *top_wts [[buffer(2)]],
                                 device const OpsMoeBucket *buckets [[buffer(3)]],
                                 device const OpsMoePlanePtr *planes [[buffer(4)]],
                                 device uchar *slot_out_raw [[buffer(5)]],
                                 constant OpsMoeParams &p [[buffer(6)]],
                                 device const uint *bucket_meta [[buffer(7)]],
                                 uint2 tgid [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    uint n_bkts = (p.fixed_buckets > 0u) ? p.fixed_buckets : bucket_meta[0];
    if (tgid.y >= n_bkts) return;
    uint base_row = tgid.x * 16u + sg * 4u;
    if (base_row >= p.hidden) return;
    OpsMoeBucket bk = buckets[tgid.y];
    uint n = min(bk.len, 8u);
    if (n == 0u) return;
    OpsMoePlanePtr ep = planes[bk.expert_id];

    uint cols = p.inter;
    uint cols4 = cols >> 2;
    bool f32_out = (p.fuse_flags & 64u) != 0u;
    device half *slot_out_h = reinterpret_cast<device half *>(slot_out_raw);
    device float *slot_out_f = reinterpret_cast<device float *>(slot_out_raw);
    device const half4 *m4p = reinterpret_cast<device const half4 *>(mid);

    // Fast 4-row ILP path for n == 1 (~60% of small-batch buckets): matches ops_moe_down_combine_par 500 GB/s!
    if (n == 1u && p.fmt <= 1u) {
        uint s0 = sorted_slots[bk.start];
        ulong m0 = ulong(s0) * cols4;
        uint n_rows = min(4u, p.hidden - base_row);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
        if (p.fmt == 0u) {
            ulong wb = ulong(p.hidden) * (cols >> 1);
            uint rs = cols >> 1, ss = cols >> 4;
            device const uint2 *w0 = reinterpret_cast<device const uint2 *>(db + ulong(base_row + 0u) * rs);
            device const uint2 *w1 = (n_rows > 1u) ? reinterpret_cast<device const uint2 *>(db + ulong(base_row + 1u) * rs) : w0;
            device const uint2 *w2 = (n_rows > 2u) ? reinterpret_cast<device const uint2 *>(db + ulong(base_row + 2u) * rs) : w0;
            device const uint2 *w3 = (n_rows > 3u) ? reinterpret_cast<device const uint2 *>(db + ulong(base_row + 3u) * rs) : w0;
            device const uchar *sc0 = db + wb + ulong(base_row + 0u) * ss;
            device const uchar *sc1 = (n_rows > 1u) ? (db + wb + ulong(base_row + 1u) * ss) : sc0;
            device const uchar *sc2 = (n_rows > 2u) ? (db + wb + ulong(base_row + 2u) * ss) : sc0;
            device const uchar *sc3 = (n_rows > 3u) ? (db + wb + ulong(base_row + 3u) * ss) : sc0;
            #define GDN1_NVFP4(ACC, PK, SVAL) do { \
                half d = dot(quant_decode_fp4_u16(ushort((PK).x & 0xFFFFu)), x0) \
                       + dot(quant_decode_fp4_u16(ushort((PK).x >> 16)),    x1) \
                       + dot(quant_decode_fp4_u16(ushort((PK).y & 0xFFFFu)), x2) \
                       + dot(quant_decode_fp4_u16(ushort((PK).y >> 16)),    x3); \
                (ACC) = fma(float(d), float(kQuantFp8E4M3[(SVAL)]), (ACC)); \
            } while (0)
            for (uint g = lane; g < ss; g += 32u) {
                uint mo = g * 4u;
                half4 x0 = m4p[m0 + mo + 0u], x1 = m4p[m0 + mo + 1u], x2 = m4p[m0 + mo + 2u], x3 = m4p[m0 + mo + 3u];
                uint2 p0 = w0[g];
                uint2 p1 = (n_rows > 1u) ? w1[g] : uint2(0u);
                uint2 p2 = (n_rows > 2u) ? w2[g] : uint2(0u);
                uint2 p3 = (n_rows > 3u) ? w3[g] : uint2(0u);
                GDN1_NVFP4(a0, p0, sc0[g]);
                if (n_rows > 1u) { GDN1_NVFP4(a1, p1, sc1[g]); }
                if (n_rows > 2u) { GDN1_NVFP4(a2, p2, sc2[g]); }
                if (n_rows > 3u) { GDN1_NVFP4(a3, p3, sc3[g]); }
            }
            #undef GDN1_NVFP4
        } else {
            ulong wb = ulong(p.hidden) * cols;
            uint ss = cols >> 5;
            device const uint4 *w0 = reinterpret_cast<device const uint4 *>(db + ulong(base_row + 0u) * cols);
            device const uint4 *w1 = (n_rows > 1u) ? reinterpret_cast<device const uint4 *>(db + ulong(base_row + 1u) * cols) : w0;
            device const uint4 *w2 = (n_rows > 2u) ? reinterpret_cast<device const uint4 *>(db + ulong(base_row + 2u) * cols) : w0;
            device const uint4 *w3 = (n_rows > 3u) ? reinterpret_cast<device const uint4 *>(db + ulong(base_row + 3u) * cols) : w0;
            device const uchar *sc0 = db + wb + ulong(base_row + 0u) * ss;
            device const uchar *sc1 = (n_rows > 1u) ? (db + wb + ulong(base_row + 1u) * ss) : sc0;
            device const uchar *sc2 = (n_rows > 2u) ? (db + wb + ulong(base_row + 2u) * ss) : sc0;
            device const uchar *sc3 = (n_rows > 3u) ? (db + wb + ulong(base_row + 3u) * ss) : sc0;
            for (uint g = lane; g < ss; g += 32u) {
                half d0 = 0.0h, d1 = 0.0h, d2 = 0.0h, d3 = 0.0h;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 2u; ++j) {
                    uint mo = g * 8u + j * 4u;
                    half4 x0 = m4p[m0 + mo + 0u], x1 = m4p[m0 + mo + 1u], x2 = m4p[m0 + mo + 2u], x3 = m4p[m0 + mo + 3u];
                    uint4 pk0 = w0[g * 2u + j];
                    d0 += dot(quant_decode_fp8_u32(pk0.x), x0) + dot(quant_decode_fp8_u32(pk0.y), x1)
                        + dot(quant_decode_fp8_u32(pk0.z), x2) + dot(quant_decode_fp8_u32(pk0.w), x3);
                    if (n_rows > 1u) {
                        uint4 pk1 = w1[g * 2u + j];
                        d1 += dot(quant_decode_fp8_u32(pk1.x), x0) + dot(quant_decode_fp8_u32(pk1.y), x1)
                            + dot(quant_decode_fp8_u32(pk1.z), x2) + dot(quant_decode_fp8_u32(pk1.w), x3);
                    }
                    if (n_rows > 2u) {
                        uint4 pk2 = w2[g * 2u + j];
                        d2 += dot(quant_decode_fp8_u32(pk2.x), x0) + dot(quant_decode_fp8_u32(pk2.y), x1)
                            + dot(quant_decode_fp8_u32(pk2.z), x2) + dot(quant_decode_fp8_u32(pk2.w), x3);
                    }
                    if (n_rows > 3u) {
                        uint4 pk3 = w3[g * 2u + j];
                        d3 += dot(quant_decode_fp8_u32(pk3.x), x0) + dot(quant_decode_fp8_u32(pk3.y), x1)
                            + dot(quant_decode_fp8_u32(pk3.z), x2) + dot(quant_decode_fp8_u32(pk3.w), x3);
                    }
                }
                uint e0 = uint(sc0[g]); a0 = fma(float(d0), (e0 == 0u) ? 5.8774718e-39f : as_type<float>(e0 << 23), a0);
                if (n_rows > 1u) { uint e1 = uint(sc1[g]); a1 = fma(float(d1), (e1 == 0u) ? 5.8774718e-39f : as_type<float>(e1 << 23), a1); }
                if (n_rows > 2u) { uint e2 = uint(sc2[g]); a2 = fma(float(d2), (e2 == 0u) ? 5.8774718e-39f : as_type<float>(e2 << 23), a2); }
                if (n_rows > 3u) { uint e3 = uint(sc3[g]); a3 = fma(float(d3), (e3 == 0u) ? 5.8774718e-39f : as_type<float>(e3 << 23), a3); }
            }
        }
        float sc_out = top_wts[s0] * ep.down_scale2;
        float v0 = simd_sum(a0) * sc_out;
        float v1 = (n_rows > 1u) ? (simd_sum(a1) * sc_out) : 0.0f;
        float v2 = (n_rows > 2u) ? (simd_sum(a2) * sc_out) : 0.0f;
        float v3 = (n_rows > 3u) ? (simd_sum(a3) * sc_out) : 0.0f;
        if (lane == 0u) {
            ulong dst = ulong(s0) * p.hidden + base_row;
            if (f32_out) {
                slot_out_f[dst + 0u] = v0;
                if (n_rows > 1u) slot_out_f[dst + 1u] = v1;
                if (n_rows > 2u) slot_out_f[dst + 2u] = v2;
                if (n_rows > 3u) slot_out_f[dst + 3u] = v3;
            } else {
                slot_out_h[dst + 0u] = half(clamp(v0, -65504.0f, 65504.0f));
                if (n_rows > 1u) slot_out_h[dst + 1u] = half(clamp(v1, -65504.0f, 65504.0f));
                if (n_rows > 2u) slot_out_h[dst + 2u] = half(clamp(v2, -65504.0f, 65504.0f));
                if (n_rows > 3u) slot_out_h[dst + 3u] = half(clamp(v3, -65504.0f, 65504.0f));
            }
        }
        return;
    }

    uint s0 = sorted_slots[bk.start + 0u];
    uint s1 = (n > 1u) ? sorted_slots[bk.start + 1u] : s0;
    uint s2 = (n > 2u) ? sorted_slots[bk.start + 2u] : s0;
    uint s3 = (n > 3u) ? sorted_slots[bk.start + 3u] : s0;
    uint s4 = (n > 4u) ? sorted_slots[bk.start + 4u] : s0;
    uint s5 = (n > 5u) ? sorted_slots[bk.start + 5u] : s0;
    uint s6 = (n > 6u) ? sorted_slots[bk.start + 6u] : s0;
    uint s7 = (n > 7u) ? sorted_slots[bk.start + 7u] : s0;
    ulong m0 = ulong(s0) * cols4;
    ulong m1 = ulong(s1) * cols4;
    ulong m2 = ulong(s2) * cols4;
    ulong m3 = ulong(s3) * cols4;
    ulong m4 = ulong(s4) * cols4;
    ulong m5 = ulong(s5) * cols4;
    ulong m6 = ulong(s6) * cols4;
    ulong m7 = ulong(s7) * cols4;

    for (uint ri = 0u; ri < 4u; ++ri) {
        uint row = base_row + ri;
        if (row >= p.hidden) break;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        if (p.fmt == 0u) {
            device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
            ulong wb = ulong(p.hidden) * (cols >> 1);
            device const uint2 *dw64 = reinterpret_cast<device const uint2 *>(db + ulong(row) * (cols >> 1));
            device const uchar *ds = db + wb + ulong(row) * (cols >> 4);
            for (uint g = lane; g < (cols >> 4); g += 32u) {
                uint2 dp = dw64[g];
                float dsc = float(kQuantFp8E4M3[ds[g]]);
                half4 w0 = quant_decode_fp4_u16(ushort(dp.x & 0xFFFFu));
                half4 w1 = quant_decode_fp4_u16(ushort(dp.x >> 16));
                half4 w2 = quant_decode_fp4_u16(ushort(dp.y & 0xFFFFu));
                half4 w3 = quant_decode_fp4_u16(ushort(dp.y >> 16));
                uint mo = g * 4u;
                #define DN_NVFP4_STEP(K, BASE) do { \
                    half d = dot(w0, m4p[(BASE) + mo + 0u]) + dot(w1, m4p[(BASE) + mo + 1u]) \
                           + dot(w2, m4p[(BASE) + mo + 2u]) + dot(w3, m4p[(BASE) + mo + 3u]); \
                    a##K = fma(float(d), dsc, a##K); \
                } while (0)
                DN_NVFP4_STEP(0, m0);
                if (n > 1u) { DN_NVFP4_STEP(1, m1); }
                if (n > 2u) { DN_NVFP4_STEP(2, m2); }
                if (n > 3u) { DN_NVFP4_STEP(3, m3); }
                if (n > 4u) { DN_NVFP4_STEP(4, m4); }
                if (n > 5u) { DN_NVFP4_STEP(5, m5); }
                if (n > 6u) { DN_NVFP4_STEP(6, m6); }
                if (n > 7u) { DN_NVFP4_STEP(7, m7); }
                #undef DN_NVFP4_STEP
            }
        } else if (p.fmt == 1u) {
            device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
            ulong wb = ulong(p.hidden) * cols;
            device const uint4 *dw128 = reinterpret_cast<device const uint4 *>(db + ulong(row) * cols);
            device const uchar *ds = db + wb + ulong(row) * (cols >> 5);
            for (uint g = lane; g < (cols >> 5); g += 32u) {
                uint de = uint(ds[g]);
                float dsc = (de == 0u) ? 5.8774718e-39f : as_type<float>(de << 23);
                half d0 = 0.0h, d1 = 0.0h, d2 = 0.0h, d3 = 0.0h, d4 = 0.0h, d5 = 0.0h, d6 = 0.0h, d7 = 0.0h;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 2u; ++j) {
                    uint4 dp = dw128[g * 2u + j];
                    half4 w0 = quant_decode_fp8_u32(dp.x), w1 = quant_decode_fp8_u32(dp.y);
                    half4 w2 = quant_decode_fp8_u32(dp.z), w3 = quant_decode_fp8_u32(dp.w);
                    uint mo = g * 8u + j * 4u;
                    #define DN_MXFP8_STEP(K, BASE) do { \
                        d##K += dot(w0, m4p[(BASE) + mo + 0u]) + dot(w1, m4p[(BASE) + mo + 1u]) \
                              + dot(w2, m4p[(BASE) + mo + 2u]) + dot(w3, m4p[(BASE) + mo + 3u]); \
                    } while (0)
                    DN_MXFP8_STEP(0, m0);
                    if (n > 1u) { DN_MXFP8_STEP(1, m1); }
                    if (n > 2u) { DN_MXFP8_STEP(2, m2); }
                    if (n > 3u) { DN_MXFP8_STEP(3, m3); }
                    if (n > 4u) { DN_MXFP8_STEP(4, m4); }
                    if (n > 5u) { DN_MXFP8_STEP(5, m5); }
                    if (n > 6u) { DN_MXFP8_STEP(6, m6); }
                    if (n > 7u) { DN_MXFP8_STEP(7, m7); }
                    #undef DN_MXFP8_STEP
                }
                a0 = fma(float(d0), dsc, a0);
                if (n > 1u) a1 = fma(float(d1), dsc, a1);
                if (n > 2u) a2 = fma(float(d2), dsc, a2);
                if (n > 3u) a3 = fma(float(d3), dsc, a3);
                if (n > 4u) a4 = fma(float(d4), dsc, a4);
                if (n > 5u) a5 = fma(float(d5), dsc, a5);
                if (n > 6u) a6 = fma(float(d6), dsc, a6);
                if (n > 7u) a7 = fma(float(d7), dsc, a7);
            }
        } else {
            device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
            ulong wb = ulong(p.hidden) * (cols >> 1);
            ulong sb = ulong(p.hidden) * (cols >> 6) * 2u;
            device const uint *dw = reinterpret_cast<device const uint *>(db + ulong(row) * (cols >> 1));
            device const ushort *ds = reinterpret_cast<device const ushort *>(db + wb) + ulong(row) * (cols >> 6);
            device const ushort *dbi = reinterpret_cast<device const ushort *>(db + wb + sb) + ulong(row) * (cols >> 6);
            for (uint col = 0u; col < cols; col += 256u) {
                if (col + lane * 8u < cols) {
                    uint wi = (col >> 3) + lane;
                    uint gi = (col >> 6) + (lane >> 3);
                    uint dp = dw[wi];
                    float dsc = unpack_bf16_1(ds[gi]), dbv = unpack_bf16_1(dbi[gi]);
                    float4 wa = float4(dp & 15u, (dp >> 4) & 15u, (dp >> 8) & 15u, (dp >> 12) & 15u) * dsc + dbv;
                    float4 wb4 = float4((dp >> 16) & 15u, (dp >> 20) & 15u, (dp >> 24) & 15u, dp >> 28) * dsc + dbv;
                    uint mo = (col >> 2) + lane * 2u;
                    #define DN_AFF_STEP(K, BASE) do { \
                        a##K += dot(wa, float4(m4p[(BASE) + mo])) + dot(wb4, float4(m4p[(BASE) + mo + 1u])); \
                    } while (0)
                    DN_AFF_STEP(0, m0);
                    if (n > 1u) { DN_AFF_STEP(1, m1); }
                    if (n > 2u) { DN_AFF_STEP(2, m2); }
                    if (n > 3u) { DN_AFF_STEP(3, m3); }
                    if (n > 4u) { DN_AFF_STEP(4, m4); }
                    if (n > 5u) { DN_AFF_STEP(5, m5); }
                    if (n > 6u) { DN_AFF_STEP(6, m6); }
                    if (n > 7u) { DN_AFF_STEP(7, m7); }
                    #undef DN_AFF_STEP
                }
            }
        }

        #define DN_STORE(K, SL) do { \
            float v = simd_sum(a##K) * (top_wts[SL] * ep.down_scale2); \
            if (lane == 0u) { \
                if (f32_out) slot_out_f[ulong(SL) * p.hidden + row] = v; \
                else         slot_out_h[ulong(SL) * p.hidden + row] = half(clamp(v, -65504.0f, 65504.0f)); \
            } \
        } while (0)
        DN_STORE(0, s0);
        if (n > 1u) { DN_STORE(1, s1); }
        if (n > 2u) { DN_STORE(2, s2); }
        if (n > 3u) { DN_STORE(3, s3); }
        if (n > 4u) { DN_STORE(4, s4); }
        if (n > 5u) { DN_STORE(5, s5); }
        if (n > 6u) { DN_STORE(6, s6); }
        if (n > 7u) { DN_STORE(7, s7); }
        #undef DN_STORE
    }
}

// Sum top_k per-slot FP16 (or FP32 when fuse_flags & 64u) outputs into FP32 out[count, hidden].
// When (fuse_flags & 32u) != 0, `slot_out` is stored in contiguous bucket-sorted order and
// `sorted_slots[n_slots + s]` maps slot `s` -> sorted row, multiplying by `top_wts[s]` on gather!
kernel void ops_moe_slot_reduce(device const uchar *slot_out_raw [[buffer(0)]],
                                device float *out [[buffer(1)]],
                                constant OpsMoeParams &p [[buffer(2)]],
                                device const uint *sorted_slots [[buffer(3)]],
                                device const float *top_wts [[buffer(4)]],
                                uint2 gid [[thread_position_in_grid]]) {
    uint t = gid.y;
    if (t >= p.count) return;
    ulong sbase = ulong(t) * p.top_k;
    bool sorted_mode = (p.fuse_flags & 32u) != 0u;
    bool f32_in = (p.fuse_flags & 64u) != 0u;
    ulong n_slots = ulong(p.count) * p.top_k;
    if ((p.hidden & 3u) == 0u) {
        uint h4 = p.hidden >> 2;
        uint d4 = gid.x;
        if (d4 >= h4) return;
        device float4 *o4 = reinterpret_cast<device float4 *>(out);
        if (f32_in && !sorted_mode) {
            device const float4 *f4 = reinterpret_cast<device const float4 *>(slot_out_raw);
            float4 sum;
            if (p.top_k == 8u) {
                // Exact pairwise butterfly reduction tree matching ops_moe_down_combine_par bit-for-bit!
                float4 v0 = f4[(sbase + 0u) * h4 + d4] + f4[(sbase + 4u) * h4 + d4];
                float4 v1 = f4[(sbase + 1u) * h4 + d4] + f4[(sbase + 5u) * h4 + d4];
                float4 v2 = f4[(sbase + 2u) * h4 + d4] + f4[(sbase + 6u) * h4 + d4];
                float4 v3 = f4[(sbase + 3u) * h4 + d4] + f4[(sbase + 7u) * h4 + d4];
                sum = (v0 + v2) + (v1 + v3);
            } else {
                sum = float4(0.0f);
                for (uint k = 0u; k < p.top_k; ++k) sum += f4[(sbase + k) * h4 + d4];
            }
            o4[ulong(t) * h4 + d4] = sum;
            return;
        }
        device const half4 *s4 = reinterpret_cast<device const half4 *>(slot_out_raw);
        float4 sum = float4(0.0f);
        if (sorted_mode) {
            for (uint k = 0u; k < p.top_k; ++k) {
                ulong sl = sbase + k;
                ulong pos = ulong(sorted_slots[n_slots + sl]);
                sum += float4(s4[pos * h4 + d4]) * top_wts[sl];
            }
        } else {
            for (uint k = 0u; k < p.top_k; ++k) {
                sum += float4(s4[(sbase + k) * h4 + d4]);
            }
        }
        o4[ulong(t) * h4 + d4] = sum;
        return;
    }
    uint d = gid.x;
    if (d >= p.hidden) return;
    if (f32_in && !sorted_mode) {
        device const float *f1 = reinterpret_cast<device const float *>(slot_out_raw);
        float sum = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) sum += f1[(sbase + k) * p.hidden + d];
        out[ulong(t) * p.hidden + d] = sum;
        return;
    }
    device const half *slot_out = reinterpret_cast<device const half *>(slot_out_raw);
    float sum = 0.0f;
    if (sorted_mode) {
        for (uint k = 0u; k < p.top_k; ++k) {
            ulong sl = sbase + k;
            ulong pos = ulong(sorted_slots[n_slots + sl]);
            sum += float(slot_out[pos * p.hidden + d]) * top_wts[sl];
        }
    } else {
        for (uint k = 0u; k < p.top_k; ++k) {
            sum += float(slot_out[(sbase + k) * p.hidden + d]);
        }
    }
    out[ulong(t) * p.hidden + d] = sum;
}

// Low-register small-batch grouped MoE gate+up+act (tile_m = 4, n <= 4, 16-lane exact NVFP4 coalescing!).
// Grid: ((inter + 15) / 16, grid_buckets, 1), TG = 128 (4 SIMDs = 8 half-SIMDs).
// Matches ops_moe_gate_up_act bit-for-bit across NVFP4, MXFP8, and Affine4 with ~2x higher GPU occupancy!
kernel void ops_moe_grouped_gate_up_t4(device const uchar *x_raw [[buffer(0)]],
                                       device const uint *sorted_slots [[buffer(1)]],
                                       device const OpsMoeBucket *buckets [[buffer(2)]],
                                       device const OpsMoePlanePtr *planes [[buffer(3)]],
                                       device half *mid [[buffer(4)]],
                                       constant OpsMoeParams &p [[buffer(5)]],
                                       device const uint *bucket_meta [[buffer(6)]],
                                       uint2 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
    uint n_bkts = (p.fixed_buckets > 0u) ? p.fixed_buckets : bucket_meta[0];
    if (tgid.y >= n_bkts) return;
    OpsMoeBucket bk = buckets[tgid.y];
    uint n = min(bk.len, 4u);
    if (n == 0u) return;

    threadgroup uint s_tg[4];
    threadgroup uint b_tg[4];
    uint cols = p.hidden;
    uint cols4 = cols >> 2;
    if (tid < n) {
        uint s = sorted_slots[bk.start + tid];
        s_tg[tid] = s;
        b_tg[tid] = (s / p.top_k) * cols4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    OpsMoePlanePtr ep = planes[bk.expert_id];
    device const half4 *xh4 = reinterpret_cast<device const half4 *>(x_raw);

    if (p.fmt == 0u) {
        uint sub_sg = lane >> 4;
        uint sub_lane = lane & 15u;
        uint r0 = tgid.x * 16u + sg * 4u + sub_sg * 2u;
        if (r0 >= p.inter) return;
        device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
        device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
        ulong wb = ulong(p.inter) * (cols >> 1);
        uint rs = cols >> 1, ss = cols >> 4;

        if (n == 1u) {
            uint r1 = r0 + 1u;
            bool v1 = r1 < p.inter;
            uint s0 = s_tg[0], b0 = b_tg[0];
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            device const uint2 *gw0 = reinterpret_cast<device const uint2 *>(gb + ulong(r0) * rs);
            device const uint2 *gw1 = v1 ? reinterpret_cast<device const uint2 *>(gb + ulong(r1) * rs) : gw0;
            device const uchar *gs0 = gb + wb + ulong(r0) * ss;
            device const uchar *gs1 = v1 ? (gb + wb + ulong(r1) * ss) : gs0;
            device const uint2 *uw0 = reinterpret_cast<device const uint2 *>(ub + ulong(r0) * rs);
            device const uint2 *uw1 = v1 ? reinterpret_cast<device const uint2 *>(ub + ulong(r1) * rs) : uw0;
            device const uchar *us0 = ub + wb + ulong(r0) * ss;
            device const uchar *us1 = v1 ? (ub + wb + ulong(r1) * ss) : us0;
            for (uint g = sub_lane; g < ss; g += 16u) {
                uint xo = g * 4u;
                half4 a0 = xh4[b0 + xo + 0u], a1 = xh4[b0 + xo + 1u], a2 = xh4[b0 + xo + 2u], a3 = xh4[b0 + xo + 3u];
                uint2 gp0 = gw0[g], up0 = uw0[g];
                half dg0 = dot(quant_decode_fp4_u16(ushort(gp0.x & 0xFFFFu)), a0)
                         + dot(quant_decode_fp4_u16(ushort(gp0.x >> 16)),    a1)
                         + dot(quant_decode_fp4_u16(ushort(gp0.y & 0xFFFFu)), a2)
                         + dot(quant_decode_fp4_u16(ushort(gp0.y >> 16)),    a3);
                half du0 = dot(quant_decode_fp4_u16(ushort(up0.x & 0xFFFFu)), a0)
                         + dot(quant_decode_fp4_u16(ushort(up0.x >> 16)),    a1)
                         + dot(quant_decode_fp4_u16(ushort(up0.y & 0xFFFFu)), a2)
                         + dot(quant_decode_fp4_u16(ushort(up0.y >> 16)),    a3);
                ag0 = fma(float(dg0), float(kQuantFp8E4M3[gs0[g]]), ag0);
                au0 = fma(float(du0), float(kQuantFp8E4M3[us0[g]]), au0);
                if (v1) {
                    uint2 gp1 = gw1[g], up1 = uw1[g];
                    half dg1 = dot(quant_decode_fp4_u16(ushort(gp1.x & 0xFFFFu)), a0)
                             + dot(quant_decode_fp4_u16(ushort(gp1.x >> 16)),    a1)
                             + dot(quant_decode_fp4_u16(ushort(gp1.y & 0xFFFFu)), a2)
                             + dot(quant_decode_fp4_u16(ushort(gp1.y >> 16)),    a3);
                    half du1 = dot(quant_decode_fp4_u16(ushort(up1.x & 0xFFFFu)), a0)
                             + dot(quant_decode_fp4_u16(ushort(up1.x >> 16)),    a1)
                             + dot(quant_decode_fp4_u16(ushort(up1.y & 0xFFFFu)), a2)
                             + dot(quant_decode_fp4_u16(ushort(up1.y >> 16)),    a3);
                    ag1 = fma(float(dg1), float(kQuantFp8E4M3[gs1[g]]), ag1);
                    au1 = fma(float(du1), float(kQuantFp8E4M3[us1[g]]), au1);
                }
            }
            float g0v = ops_half_simd_sum(ag0) * ep.gate_scale2;
            float u0v = ops_half_simd_sum(au0) * ep.up_scale2;
            if (sub_lane == 0u) mid[ulong(s0) * p.inter + r0] = half(ops_moe_act(g0v, u0v, p.act_mode, p.gate_cap, p.up_cap));
            if (v1) {
                float g1v = ops_half_simd_sum(ag1) * ep.gate_scale2;
                float u1v = ops_half_simd_sum(au1) * ep.up_scale2;
                if (sub_lane == 0u) mid[ulong(s0) * p.inter + r1] = half(ops_moe_act(g1v, u1v, p.act_mode, p.gate_cap, p.up_cap));
            }
            return;
        }

        if (n == 2u) {
            uint r1 = r0 + 1u;
            bool v1 = r1 < p.inter;
            uint s0 = s_tg[0], s1 = s_tg[1];
            uint b0 = b_tg[0], b1 = b_tg[1];
            float ag00 = 0.0f, au00 = 0.0f, ag01 = 0.0f, au01 = 0.0f;
            float ag10 = 0.0f, au10 = 0.0f, ag11 = 0.0f, au11 = 0.0f;
            device const uint2 *gw0 = reinterpret_cast<device const uint2 *>(gb + ulong(r0) * rs);
            device const uint2 *gw1 = v1 ? reinterpret_cast<device const uint2 *>(gb + ulong(r1) * rs) : gw0;
            device const uchar *gs0 = gb + wb + ulong(r0) * ss;
            device const uchar *gs1 = v1 ? (gb + wb + ulong(r1) * ss) : gs0;
            device const uint2 *uw0 = reinterpret_cast<device const uint2 *>(ub + ulong(r0) * rs);
            device const uint2 *uw1 = v1 ? reinterpret_cast<device const uint2 *>(ub + ulong(r1) * rs) : uw0;
            device const uchar *us0 = ub + wb + ulong(r0) * ss;
            device const uchar *us1 = v1 ? (ub + wb + ulong(r1) * ss) : us0;
            for (uint g = sub_lane; g < ss; g += 16u) {
                uint xo = g * 4u;
                half4 a0 = xh4[b0 + xo + 0u], a1 = xh4[b0 + xo + 1u], a2 = xh4[b0 + xo + 2u], a3 = xh4[b0 + xo + 3u];
                half4 c0 = xh4[b1 + xo + 0u], c1 = xh4[b1 + xo + 1u], c2 = xh4[b1 + xo + 2u], c3 = xh4[b1 + xo + 3u];
                uint2 gp0 = gw0[g], up0 = uw0[g];
                float gsc0 = float(kQuantFp8E4M3[gs0[g]]), usc0 = float(kQuantFp8E4M3[us0[g]]);
                half4 g0a = quant_decode_fp4_u16(ushort(gp0.x & 0xFFFFu)), g0b = quant_decode_fp4_u16(ushort(gp0.x >> 16));
                half4 g0c = quant_decode_fp4_u16(ushort(gp0.y & 0xFFFFu)), g0d = quant_decode_fp4_u16(ushort(gp0.y >> 16));
                half4 u0a = quant_decode_fp4_u16(ushort(up0.x & 0xFFFFu)), u0b = quant_decode_fp4_u16(ushort(up0.x >> 16));
                half4 u0c = quant_decode_fp4_u16(ushort(up0.y & 0xFFFFu)), u0d = quant_decode_fp4_u16(ushort(up0.y >> 16));
                ag00 = fma(float(half(dot(g0a, a0) + dot(g0b, a1) + dot(g0c, a2) + dot(g0d, a3))), gsc0, ag00);
                au00 = fma(float(half(dot(u0a, a0) + dot(u0b, a1) + dot(u0c, a2) + dot(u0d, a3))), usc0, au00);
                ag01 = fma(float(half(dot(g0a, c0) + dot(g0b, c1) + dot(g0c, c2) + dot(g0d, c3))), gsc0, ag01);
                au01 = fma(float(half(dot(u0a, c0) + dot(u0b, c1) + dot(u0c, c2) + dot(u0d, c3))), usc0, au01);
                if (v1) {
                    uint2 gp1 = gw1[g], up1 = uw1[g];
                    float gsc1 = float(kQuantFp8E4M3[gs1[g]]), usc1 = float(kQuantFp8E4M3[us1[g]]);
                    half4 g1a = quant_decode_fp4_u16(ushort(gp1.x & 0xFFFFu)), g1b = quant_decode_fp4_u16(ushort(gp1.x >> 16));
                    half4 g1c = quant_decode_fp4_u16(ushort(gp1.y & 0xFFFFu)), g1d = quant_decode_fp4_u16(ushort(gp1.y >> 16));
                    half4 u1a = quant_decode_fp4_u16(ushort(up1.x & 0xFFFFu)), u1b = quant_decode_fp4_u16(ushort(up1.x >> 16));
                    half4 u1c = quant_decode_fp4_u16(ushort(up1.y & 0xFFFFu)), u1d = quant_decode_fp4_u16(ushort(up1.y >> 16));
                    ag10 = fma(float(half(dot(g1a, a0) + dot(g1b, a1) + dot(g1c, a2) + dot(g1d, a3))), gsc1, ag10);
                    au10 = fma(float(half(dot(u1a, a0) + dot(u1b, a1) + dot(u1c, a2) + dot(u1d, a3))), usc1, au10);
                    ag11 = fma(float(half(dot(g1a, c0) + dot(g1b, c1) + dot(g1c, c2) + dot(g1d, c3))), gsc1, ag11);
                    au11 = fma(float(half(dot(u1a, c0) + dot(u1b, c1) + dot(u1c, c2) + dot(u1d, c3))), usc1, au11);
                }
            }
            float g00v = ops_half_simd_sum(ag00) * ep.gate_scale2, u00v = ops_half_simd_sum(au00) * ep.up_scale2;
            float g01v = ops_half_simd_sum(ag01) * ep.gate_scale2, u01v = ops_half_simd_sum(au01) * ep.up_scale2;
            if (sub_lane == 0u) {
                mid[ulong(s0) * p.inter + r0] = half(ops_moe_act(g00v, u00v, p.act_mode, p.gate_cap, p.up_cap));
                mid[ulong(s1) * p.inter + r0] = half(ops_moe_act(g01v, u01v, p.act_mode, p.gate_cap, p.up_cap));
            }
            if (v1) {
                float g10v = ops_half_simd_sum(ag10) * ep.gate_scale2, u10v = ops_half_simd_sum(au10) * ep.up_scale2;
                float g11v = ops_half_simd_sum(ag11) * ep.gate_scale2, u11v = ops_half_simd_sum(au11) * ep.up_scale2;
                if (sub_lane == 0u) {
                    mid[ulong(s0) * p.inter + r1] = half(ops_moe_act(g10v, u10v, p.act_mode, p.gate_cap, p.up_cap));
                    mid[ulong(s1) * p.inter + r1] = half(ops_moe_act(g11v, u11v, p.act_mode, p.gate_cap, p.up_cap));
                }
            }
            return;
        }

        uint b0 = b_tg[0], b1 = b_tg[1];
        uint b2 = (n > 2u) ? b_tg[2] : b0;
        uint b3 = (n > 3u) ? b_tg[3] : b0;
        for (uint ri = 0u; ri < 2u; ++ri) {
            uint row = r0 + ri;
            if (row >= p.inter) break;
            device const uint2 *gw64 = reinterpret_cast<device const uint2 *>(gb + ulong(row) * rs);
            device const uchar *gs = gb + wb + ulong(row) * ss;
            device const uint2 *uw64 = reinterpret_cast<device const uint2 *>(ub + ulong(row) * rs);
            device const uchar *us = ub + wb + ulong(row) * ss;
            float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
            float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
            for (uint g = sub_lane; g < ss; g += 16u) {
                uint2 gp = gw64[g], up = uw64[g];
                float gsc = float(kQuantFp8E4M3[gs[g]]);
                float usc = float(kQuantFp8E4M3[us[g]]);
                half4 gw0 = quant_decode_fp4_u16(ushort(gp.x & 0xFFFFu));
                half4 gw1 = quant_decode_fp4_u16(ushort(gp.x >> 16));
                half4 gw2 = quant_decode_fp4_u16(ushort(gp.y & 0xFFFFu));
                half4 gw3 = quant_decode_fp4_u16(ushort(gp.y >> 16));
                half4 uw0 = quant_decode_fp4_u16(ushort(up.x & 0xFFFFu));
                half4 uw1 = quant_decode_fp4_u16(ushort(up.x >> 16));
                half4 uw2 = quant_decode_fp4_u16(ushort(up.y & 0xFFFFu));
                half4 uw3 = quant_decode_fp4_u16(ushort(up.y >> 16));
                uint xo = g * 4u;
                #define GUT4_STEP(K, BASE) do { \
                    half4 a0 = xh4[(BASE) + xo + 0u], a1 = xh4[(BASE) + xo + 1u]; \
                    half4 a2 = xh4[(BASE) + xo + 2u], a3 = xh4[(BASE) + xo + 3u]; \
                    half dg = dot(gw0, a0) + dot(gw1, a1) + dot(gw2, a2) + dot(gw3, a3); \
                    half du = dot(uw0, a0) + dot(uw1, a1) + dot(uw2, a2) + dot(uw3, a3); \
                    ag##K = fma(float(dg), gsc, ag##K); \
                    au##K = fma(float(du), usc, au##K); \
                } while (0)
                GUT4_STEP(0, b0);
                GUT4_STEP(1, b1);
                if (n > 2u) { GUT4_STEP(2, b2); }
                if (n > 3u) { GUT4_STEP(3, b3); }
                #undef GUT4_STEP
            }
            #define GUT4_STORE(K) do { \
                float gv = ops_half_simd_sum(ag##K) * ep.gate_scale2; \
                float uv = ops_half_simd_sum(au##K) * ep.up_scale2; \
                if (sub_lane == 0u) mid[ulong(s_tg[K]) * p.inter + row] = half(ops_moe_act(gv, uv, p.act_mode, p.gate_cap, p.up_cap)); \
            } while (0)
            GUT4_STORE(0);
            GUT4_STORE(1);
            if (n > 2u) { GUT4_STORE(2); }
            if (n > 3u) { GUT4_STORE(3); }
            #undef GUT4_STORE
        }
        return;
    }

    // MXFP8 & Affine4 (32-lane exact match with ops_moe_gate_up_act, n <= 4 low registers!)
    uint base_row = tgid.x * 16u + sg * 4u;
    if (base_row >= p.inter) return;
    uint b0 = b_tg[0];
    uint b1 = (n > 1u) ? b_tg[1] : b0;
    uint b2 = (n > 2u) ? b_tg[2] : b0;
    uint b3 = (n > 3u) ? b_tg[3] : b0;
    for (uint ri = 0u; ri < 4u; ++ri) {
        uint row = base_row + ri;
        if (row >= p.inter) break;
        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
        if (p.fmt == 1u) {
            device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
            device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
            ulong wb = ulong(p.inter) * cols;
            device const uint4 *gw128 = reinterpret_cast<device const uint4 *>(gb + ulong(row) * cols);
            device const uchar *gs = gb + wb + ulong(row) * (cols >> 5);
            device const uint4 *uw128 = reinterpret_cast<device const uint4 *>(ub + ulong(row) * cols);
            device const uchar *us = ub + wb + ulong(row) * (cols >> 5);
            for (uint g = lane; g < (cols >> 5); g += 32u) {
                uint ge = uint(gs[g]), ue = uint(us[g]);
                float gsc = (ge == 0u) ? 5.8774718e-39f : as_type<float>(ge << 23);
                float usc = (ue == 0u) ? 5.8774718e-39f : as_type<float>(ue << 23);
                half dg0 = 0.0h, dg1 = 0.0h, dg2 = 0.0h, dg3 = 0.0h;
                half du0 = 0.0h, du1 = 0.0h, du2 = 0.0h, du3 = 0.0h;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 2u; ++j) {
                    uint4 gp = gw128[g * 2u + j], up = uw128[g * 2u + j];
                    half4 gw0 = quant_decode_fp8_u32(gp.x), gw1 = quant_decode_fp8_u32(gp.y);
                    half4 gw2 = quant_decode_fp8_u32(gp.z), gw3 = quant_decode_fp8_u32(gp.w);
                    half4 uw0 = quant_decode_fp8_u32(up.x), uw1 = quant_decode_fp8_u32(up.y);
                    half4 uw2 = quant_decode_fp8_u32(up.z), uw3 = quant_decode_fp8_u32(up.w);
                    uint xo = g * 8u + j * 4u;
                    #define GUM8_T4(K, BASE) do { \
                        half4 a0 = xh4[(BASE) + xo + 0u], a1 = xh4[(BASE) + xo + 1u]; \
                        half4 a2 = xh4[(BASE) + xo + 2u], a3 = xh4[(BASE) + xo + 3u]; \
                        dg##K += dot(gw0, a0) + dot(gw1, a1) + dot(gw2, a2) + dot(gw3, a3); \
                        du##K += dot(uw0, a0) + dot(uw1, a1) + dot(uw2, a2) + dot(uw3, a3); \
                    } while (0)
                    GUM8_T4(0, b0);
                    if (n > 1u) { GUM8_T4(1, b1); }
                    if (n > 2u) { GUM8_T4(2, b2); }
                    if (n > 3u) { GUM8_T4(3, b3); }
                    #undef GUM8_T4
                }
                ag0 = fma(float(dg0), gsc, ag0); au0 = fma(float(du0), usc, au0);
                if (n > 1u) { ag1 = fma(float(dg1), gsc, ag1); au1 = fma(float(du1), usc, au1); }
                if (n > 2u) { ag2 = fma(float(dg2), gsc, ag2); au2 = fma(float(du2), usc, au2); }
                if (n > 3u) { ag3 = fma(float(dg3), gsc, ag3); au3 = fma(float(du3), usc, au3); }
            }
        } else {
            device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
            device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
            ulong wb = ulong(p.inter) * (cols >> 1);
            ulong sb = ulong(p.inter) * (cols >> 6) * 2u;
            device const uint *gw = reinterpret_cast<device const uint *>(gb + ulong(row) * (cols >> 1));
            device const ushort *gs = reinterpret_cast<device const ushort *>(gb + wb) + ulong(row) * (cols >> 6);
            device const ushort *gbi = reinterpret_cast<device const ushort *>(gb + wb + sb) + ulong(row) * (cols >> 6);
            device const uint *uw = reinterpret_cast<device const uint *>(ub + ulong(row) * (cols >> 1));
            device const ushort *us = reinterpret_cast<device const ushort *>(ub + wb) + ulong(row) * (cols >> 6);
            device const ushort *ubi = reinterpret_cast<device const ushort *>(ub + wb + sb) + ulong(row) * (cols >> 6);
            for (uint col = 0u; col < cols; col += 256u) {
                if (col + lane * 8u < cols) {
                    uint wi = (col >> 3) + lane;
                    uint gi = (col >> 6) + (lane >> 3);
                    uint gp = gw[wi], up = uw[wi];
                    float gsc = unpack_bf16_1(gs[gi]), gbv = unpack_bf16_1(gbi[gi]);
                    float usc = unpack_bf16_1(us[gi]), ubv = unpack_bf16_1(ubi[gi]);
                    float4 gwa = float4(gp & 15u, (gp >> 4) & 15u, (gp >> 8) & 15u, (gp >> 12) & 15u) * gsc + gbv;
                    float4 gwb = float4((gp >> 16) & 15u, (gp >> 20) & 15u, (gp >> 24) & 15u, gp >> 28) * gsc + gbv;
                    float4 uwa = float4(up & 15u, (up >> 4) & 15u, (up >> 8) & 15u, (up >> 12) & 15u) * usc + ubv;
                    float4 uwb = float4((up >> 16) & 15u, (up >> 20) & 15u, (up >> 24) & 15u, up >> 28) * usc + ubv;
                    uint xo = (col >> 2) + lane * 2u;
                    #define GUA_T4(K, BASE) do { \
                        float4 xa = float4(xh4[(BASE) + xo]), xb4 = float4(xh4[(BASE) + xo + 1u]); \
                        ag##K += dot(gwa, xa) + dot(gwb, xb4); \
                        au##K += dot(uwa, xa) + dot(uwb, xb4); \
                    } while (0)
                    GUA_T4(0, b0);
                    if (n > 1u) { GUA_T4(1, b1); }
                    if (n > 2u) { GUA_T4(2, b2); }
                    if (n > 3u) { GUA_T4(3, b3); }
                    #undef GUA_T4
                }
            }
        }
        #define GUM_ST(K) do { \
            float gv = simd_sum(ag##K) * ep.gate_scale2; \
            float uv = simd_sum(au##K) * ep.up_scale2; \
            if (lane == 0u) mid[ulong(s_tg[K]) * p.inter + row] = half(ops_moe_act(gv, uv, p.act_mode, p.gate_cap, p.up_cap)); \
        } while (0)
        GUM_ST(0);
        if (n > 1u) { GUM_ST(1); }
        if (n > 2u) { GUM_ST(2); }
        if (n > 3u) { GUM_ST(3); }
        #undef GUM_ST
    }
}

// Low-register small-batch grouped MoE down_proj (tile_m = 4, n <= 4, 16-lane exact NVFP4 coalescing!).
// Eliminates the 25% idle SIMD lanes on inter=768 (48 = 3*16 exact!) and halves register footprint!
// Grid: ((hidden + 15) / 16, grid_buckets, 1), TG = 128 (4 SIMDs = 8 half-SIMDs).
kernel void ops_moe_grouped_down_t4(device const half *mid [[buffer(0)]],
                                    device const uint *sorted_slots [[buffer(1)]],
                                    device const float *top_wts [[buffer(2)]],
                                    device const OpsMoeBucket *buckets [[buffer(3)]],
                                    device const OpsMoePlanePtr *planes [[buffer(4)]],
                                    device float *slot_out_f [[buffer(5)]],
                                    constant OpsMoeParams &p [[buffer(6)]],
                                    device const uint *bucket_meta [[buffer(7)]],
                                    uint2 tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
    uint n_bkts = (p.fixed_buckets > 0u) ? p.fixed_buckets : bucket_meta[0];
    if (tgid.y >= n_bkts) return;
    OpsMoeBucket bk = buckets[tgid.y];
    uint n = min(bk.len, 4u);
    if (n == 0u) return;

    threadgroup uint s_tg[4];
    threadgroup uint m_tg[4];
    threadgroup float sc_tg[4];
    uint cols = p.inter;
    uint cols4 = cols >> 2;
    OpsMoePlanePtr ep = planes[bk.expert_id];
    if (tid < n) {
        uint s = sorted_slots[bk.start + tid];
        s_tg[tid] = s;
        m_tg[tid] = s * cols4;
        sc_tg[tid] = top_wts[s] * ep.down_scale2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const half4 *m4p = reinterpret_cast<device const half4 *>(mid);

    if (p.fmt == 0u) {
        uint sub_sg = lane >> 4;
        uint sub_lane = lane & 15u;
        uint r0 = tgid.x * 16u + sg * 4u + sub_sg * 2u;
        if (r0 >= p.hidden) return;
        device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
        ulong wb = ulong(p.hidden) * (cols >> 1);
        uint rs = cols >> 1, ss = cols >> 4;

        if (n == 1u) {
            uint r1 = r0 + 1u;
            bool v1 = r1 < p.hidden;
            uint s0 = s_tg[0], m0 = m_tg[0];
            float sc_out = sc_tg[0];
            float a0 = 0.0f, a1 = 0.0f;
            device const uint2 *w0 = reinterpret_cast<device const uint2 *>(db + ulong(r0) * rs);
            device const uint2 *w1 = v1 ? reinterpret_cast<device const uint2 *>(db + ulong(r1) * rs) : w0;
            device const uchar *sc0 = db + wb + ulong(r0) * ss;
            device const uchar *sc1 = v1 ? (db + wb + ulong(r1) * ss) : sc0;
            for (uint g = sub_lane; g < ss; g += 16u) {
                uint mo = g * 4u;
                half4 x0 = m4p[m0 + mo + 0u], x1 = m4p[m0 + mo + 1u], x2 = m4p[m0 + mo + 2u], x3 = m4p[m0 + mo + 3u];
                uint2 p0 = w0[g];
                half d0 = dot(quant_decode_fp4_u16(ushort(p0.x & 0xFFFFu)), x0)
                        + dot(quant_decode_fp4_u16(ushort(p0.x >> 16)),    x1)
                        + dot(quant_decode_fp4_u16(ushort(p0.y & 0xFFFFu)), x2)
                        + dot(quant_decode_fp4_u16(ushort(p0.y >> 16)),    x3);
                a0 = fma(float(d0), float(kQuantFp8E4M3[sc0[g]]), a0);
                if (v1) {
                    uint2 p1 = w1[g];
                    half d1 = dot(quant_decode_fp4_u16(ushort(p1.x & 0xFFFFu)), x0)
                            + dot(quant_decode_fp4_u16(ushort(p1.x >> 16)),    x1)
                            + dot(quant_decode_fp4_u16(ushort(p1.y & 0xFFFFu)), x2)
                            + dot(quant_decode_fp4_u16(ushort(p1.y >> 16)),    x3);
                    a1 = fma(float(d1), float(kQuantFp8E4M3[sc1[g]]), a1);
                }
            }
            float v0 = ops_half_simd_sum(a0) * sc_out;
            float v1o = v1 ? (ops_half_simd_sum(a1) * sc_out) : 0.0f;
            if (sub_lane == 0u) {
                ulong dst = ulong(s0) * p.hidden + r0;
                slot_out_f[dst] = v0;
                if (v1) slot_out_f[dst + 1u] = v1o;
            }
            return;
        }

        if (n == 2u) {
            uint r1 = r0 + 1u;
            bool v1 = r1 < p.hidden;
            uint s0 = s_tg[0], s1 = s_tg[1];
            uint m0 = m_tg[0], m1 = m_tg[1];
            float sc0o = sc_tg[0], sc1o = sc_tg[1];
            float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
            device const uint2 *w0 = reinterpret_cast<device const uint2 *>(db + ulong(r0) * rs);
            device const uint2 *w1 = v1 ? reinterpret_cast<device const uint2 *>(db + ulong(r1) * rs) : w0;
            device const uchar *sc0 = db + wb + ulong(r0) * ss;
            device const uchar *sc1 = v1 ? (db + wb + ulong(r1) * ss) : sc0;
            for (uint g = sub_lane; g < ss; g += 16u) {
                uint mo = g * 4u;
                half4 x0 = m4p[m0 + mo + 0u], x1 = m4p[m0 + mo + 1u], x2 = m4p[m0 + mo + 2u], x3 = m4p[m0 + mo + 3u];
                half4 y0 = m4p[m1 + mo + 0u], y1 = m4p[m1 + mo + 1u], y2 = m4p[m1 + mo + 2u], y3 = m4p[m1 + mo + 3u];
                uint2 p0 = w0[g];
                float dsc0 = float(kQuantFp8E4M3[sc0[g]]);
                half4 w0a = quant_decode_fp4_u16(ushort(p0.x & 0xFFFFu)), w0b = quant_decode_fp4_u16(ushort(p0.x >> 16));
                half4 w0c = quant_decode_fp4_u16(ushort(p0.y & 0xFFFFu)), w0d = quant_decode_fp4_u16(ushort(p0.y >> 16));
                a00 = fma(float(half(dot(w0a, x0) + dot(w0b, x1) + dot(w0c, x2) + dot(w0d, x3))), dsc0, a00);
                a01 = fma(float(half(dot(w0a, y0) + dot(w0b, y1) + dot(w0c, y2) + dot(w0d, y3))), dsc0, a01);
                if (v1) {
                    uint2 p1 = w1[g];
                    float dsc1 = float(kQuantFp8E4M3[sc1[g]]);
                    half4 w1a = quant_decode_fp4_u16(ushort(p1.x & 0xFFFFu)), w1b = quant_decode_fp4_u16(ushort(p1.x >> 16));
                    half4 w1c = quant_decode_fp4_u16(ushort(p1.y & 0xFFFFu)), w1d = quant_decode_fp4_u16(ushort(p1.y >> 16));
                    a10 = fma(float(half(dot(w1a, x0) + dot(w1b, x1) + dot(w1c, x2) + dot(w1d, x3))), dsc1, a10);
                    a11 = fma(float(half(dot(w1a, y0) + dot(w1b, y1) + dot(w1c, y2) + dot(w1d, y3))), dsc1, a11);
                }
            }
            float v00 = ops_half_simd_sum(a00) * sc0o;
            float v01 = ops_half_simd_sum(a01) * sc1o;
            float v10 = v1 ? (ops_half_simd_sum(a10) * sc0o) : 0.0f;
            float v11 = v1 ? (ops_half_simd_sum(a11) * sc1o) : 0.0f;
            if (sub_lane == 0u) {
                ulong d0 = ulong(s0) * p.hidden + r0;
                ulong d1 = ulong(s1) * p.hidden + r0;
                slot_out_f[d0] = v00;
                slot_out_f[d1] = v01;
                if (v1) {
                    slot_out_f[d0 + 1u] = v10;
                    slot_out_f[d1 + 1u] = v11;
                }
            }
            return;
        }

        uint m0 = m_tg[0], m1 = m_tg[1];
        uint m2 = (n > 2u) ? m_tg[2] : m0;
        uint m3 = (n > 3u) ? m_tg[3] : m0;
        for (uint ri = 0u; ri < 2u; ++ri) {
            uint row = r0 + ri;
            if (row >= p.hidden) break;
            device const uint2 *dw64 = reinterpret_cast<device const uint2 *>(db + ulong(row) * rs);
            device const uchar *ds = db + wb + ulong(row) * ss;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint g = sub_lane; g < ss; g += 16u) {
                uint2 dp = dw64[g];
                float dsc = float(kQuantFp8E4M3[ds[g]]);
                half4 w0 = quant_decode_fp4_u16(ushort(dp.x & 0xFFFFu));
                half4 w1 = quant_decode_fp4_u16(ushort(dp.x >> 16));
                half4 w2 = quant_decode_fp4_u16(ushort(dp.y & 0xFFFFu));
                half4 w3 = quant_decode_fp4_u16(ushort(dp.y >> 16));
                uint mo = g * 4u;
                #define DNT4_STEP(K, BASE) do { \
                    half d = dot(w0, m4p[(BASE) + mo + 0u]) + dot(w1, m4p[(BASE) + mo + 1u]) \
                           + dot(w2, m4p[(BASE) + mo + 2u]) + dot(w3, m4p[(BASE) + mo + 3u]); \
                    a##K = fma(float(d), dsc, a##K); \
                } while (0)
                DNT4_STEP(0, m0);
                DNT4_STEP(1, m1);
                if (n > 2u) { DNT4_STEP(2, m2); }
                if (n > 3u) { DNT4_STEP(3, m3); }
                #undef DNT4_STEP
            }
            #define DNT4_ST(K) do { \
                float v = ops_half_simd_sum(a##K) * sc_tg[K]; \
                if (sub_lane == 0u) slot_out_f[ulong(s_tg[K]) * p.hidden + row] = v; \
            } while (0)
            DNT4_ST(0);
            DNT4_ST(1);
            if (n > 2u) { DNT4_ST(2); }
            if (n > 3u) { DNT4_ST(3); }
            #undef DNT4_ST
        }
        return;
    }

    // MXFP8 & Affine4 (32-lane exact match with ops_moe_down_combine_par, n <= 4!)
    uint base_row = tgid.x * 16u + sg * 4u;
    if (base_row >= p.hidden) return;
    uint m0 = m_tg[0];
    uint m1 = (n > 1u) ? m_tg[1] : m0;
    uint m2 = (n > 2u) ? m_tg[2] : m0;
    uint m3 = (n > 3u) ? m_tg[3] : m0;
    for (uint ri = 0u; ri < 4u; ++ri) {
        uint row = base_row + ri;
        if (row >= p.hidden) break;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (p.fmt == 1u) {
            device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
            ulong wb = ulong(p.hidden) * cols;
            device const uint4 *dw128 = reinterpret_cast<device const uint4 *>(db + ulong(row) * cols);
            device const uchar *ds = db + wb + ulong(row) * (cols >> 5);
            for (uint g = lane; g < (cols >> 5); g += 32u) {
                uint de = uint(ds[g]);
                float dsc = (de == 0u) ? 5.8774718e-39f : as_type<float>(de << 23);
                half d0 = 0.0h, d1 = 0.0h, d2 = 0.0h, d3 = 0.0h;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 2u; ++j) {
                    uint4 dp = dw128[g * 2u + j];
                    half4 w0 = quant_decode_fp8_u32(dp.x), w1 = quant_decode_fp8_u32(dp.y);
                    half4 w2 = quant_decode_fp8_u32(dp.z), w3 = quant_decode_fp8_u32(dp.w);
                    uint mo = g * 8u + j * 4u;
                    #define DNM8_T4(K, BASE) do { \
                        d##K += dot(w0, m4p[(BASE) + mo + 0u]) + dot(w1, m4p[(BASE) + mo + 1u]) \
                              + dot(w2, m4p[(BASE) + mo + 2u]) + dot(w3, m4p[(BASE) + mo + 3u]); \
                    } while (0)
                    DNM8_T4(0, m0);
                    if (n > 1u) { DNM8_T4(1, m1); }
                    if (n > 2u) { DNM8_T4(2, m2); }
                    if (n > 3u) { DNM8_T4(3, m3); }
                    #undef DNM8_T4
                }
                a0 = fma(float(d0), dsc, a0);
                if (n > 1u) a1 = fma(float(d1), dsc, a1);
                if (n > 2u) a2 = fma(float(d2), dsc, a2);
                if (n > 3u) a3 = fma(float(d3), dsc, a3);
            }
        } else {
            device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
            ulong wb = ulong(p.hidden) * (cols >> 1);
            ulong sb = ulong(p.hidden) * (cols >> 6) * 2u;
            device const uint *dw = reinterpret_cast<device const uint *>(db + ulong(row) * (cols >> 1));
            device const ushort *ds = reinterpret_cast<device const ushort *>(db + wb) + ulong(row) * (cols >> 6);
            device const ushort *dbi = reinterpret_cast<device const ushort *>(db + wb + sb) + ulong(row) * (cols >> 6);
            for (uint col = 0u; col < cols; col += 256u) {
                if (col + lane * 8u < cols) {
                    uint wi = (col >> 3) + lane;
                    uint gi = (col >> 6) + (lane >> 3);
                    uint dp = dw[wi];
                    float sc = unpack_bf16_1(ds[gi]), bi = unpack_bf16_1(dbi[gi]);
                    half4 wa = half4(dp & 15u, (dp >> 4) & 15u, (dp >> 8) & 15u, (dp >> 12) & 15u) * half(sc) + half(bi);
                    half4 wb4 = half4((dp >> 16) & 15u, (dp >> 20) & 15u, (dp >> 24) & 15u, dp >> 28) * half(sc) + half(bi);
                    uint mo = wi * 2u;
                    a0 += float(dot(wa, m4p[m0 + mo]) + dot(wb4, m4p[m0 + mo + 1u]));
                    if (n > 1u) a1 += float(dot(wa, m4p[m1 + mo]) + dot(wb4, m4p[m1 + mo + 1u]));
                    if (n > 2u) a2 += float(dot(wa, m4p[m2 + mo]) + dot(wb4, m4p[m2 + mo + 1u]));
                    if (n > 3u) a3 += float(dot(wa, m4p[m3 + mo]) + dot(wb4, m4p[m3 + mo + 1u]));
                }
            }
        }
        #define DNM_ST(K) do { \
            float v = simd_sum(a##K) * sc_tg[K]; \
            if (lane == 0u) slot_out_f[ulong(s_tg[K]) * p.hidden + row] = v; \
        } while (0)
        DNM_ST(0);
        if (n > 1u) { DNM_ST(1); }
        if (n > 2u) { DNM_ST(2); }
        if (n > 3u) { DNM_ST(3); }
        #undef DNM_ST
    }
}

// Medium-batch grouped MoE gate+up+act (tile_m = 8, n <= 8, 16-lane NVFP4 coalescing!):
// Reads each unique hot expert ONCE across up to 8 tokens (eliminating 2x DRAM reads on tree verify 5..16!).
kernel void ops_moe_grouped_gate_up_t8(device const uchar *x_raw [[buffer(0)]],
                                       device const uint *sorted_slots [[buffer(1)]],
                                       device const OpsMoeBucket *buckets [[buffer(2)]],
                                       device const OpsMoePlanePtr *planes [[buffer(3)]],
                                       device half *mid [[buffer(4)]],
                                       constant OpsMoeParams &p [[buffer(5)]],
                                       device const uint *bucket_meta [[buffer(6)]],
                                       uint2 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
    uint n_bkts = (p.fixed_buckets > 0u) ? p.fixed_buckets : bucket_meta[0];
    if (tgid.y >= n_bkts) return;
    OpsMoeBucket bk = buckets[tgid.y];
    uint n = min(bk.len, 8u);
    if (n == 0u) return;

    threadgroup uint s_tg[8];
    threadgroup uint b_tg[8];
    uint cols = p.hidden;
    uint cols4 = cols >> 2;
    if (tid < n) {
        uint s = sorted_slots[bk.start + tid];
        s_tg[tid] = s;
        b_tg[tid] = (s / p.top_k) * cols4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    OpsMoePlanePtr ep = planes[bk.expert_id];
    device const half4 *xh4 = reinterpret_cast<device const half4 *>(x_raw);

    if (p.fmt == 0u) {
        uint sub_sg = lane >> 4;
        uint sub_lane = lane & 15u;
        uint r0 = tgid.x * 16u + sg * 4u + sub_sg * 2u;
        if (r0 >= p.inter) return;
        device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
        device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
        ulong wb = ulong(p.inter) * (cols >> 1);
        uint rs = cols >> 1, ss = cols >> 4;

        if (n == 1u) {
            uint r1 = r0 + 1u;
            bool v1 = r1 < p.inter;
            uint s0 = s_tg[0], b0 = b_tg[0];
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            device const uint2 *gw0 = reinterpret_cast<device const uint2 *>(gb + ulong(r0) * rs);
            device const uint2 *gw1 = v1 ? reinterpret_cast<device const uint2 *>(gb + ulong(r1) * rs) : gw0;
            device const uchar *gs0 = gb + wb + ulong(r0) * ss;
            device const uchar *gs1 = v1 ? (gb + wb + ulong(r1) * ss) : gs0;
            device const uint2 *uw0 = reinterpret_cast<device const uint2 *>(ub + ulong(r0) * rs);
            device const uint2 *uw1 = v1 ? reinterpret_cast<device const uint2 *>(ub + ulong(r1) * rs) : uw0;
            device const uchar *us0 = ub + wb + ulong(r0) * ss;
            device const uchar *us1 = v1 ? (ub + wb + ulong(r1) * ss) : us0;
            for (uint g = sub_lane; g < ss; g += 16u) {
                uint xo = g * 4u;
                half4 a0 = xh4[b0 + xo + 0u], a1 = xh4[b0 + xo + 1u], a2 = xh4[b0 + xo + 2u], a3 = xh4[b0 + xo + 3u];
                uint2 gp0 = gw0[g], up0 = uw0[g];
                half dg0 = dot(quant_decode_fp4_u16(ushort(gp0.x & 0xFFFFu)), a0) + dot(quant_decode_fp4_u16(ushort(gp0.x >> 16)), a1)
                         + dot(quant_decode_fp4_u16(ushort(gp0.y & 0xFFFFu)), a2) + dot(quant_decode_fp4_u16(ushort(gp0.y >> 16)), a3);
                half du0 = dot(quant_decode_fp4_u16(ushort(up0.x & 0xFFFFu)), a0) + dot(quant_decode_fp4_u16(ushort(up0.x >> 16)), a1)
                         + dot(quant_decode_fp4_u16(ushort(up0.y & 0xFFFFu)), a2) + dot(quant_decode_fp4_u16(ushort(up0.y >> 16)), a3);
                ag0 = fma(float(dg0), float(kQuantFp8E4M3[gs0[g]]), ag0);
                au0 = fma(float(du0), float(kQuantFp8E4M3[us0[g]]), au0);
                if (v1) {
                    uint2 gp1 = gw1[g], up1 = uw1[g];
                    half dg1 = dot(quant_decode_fp4_u16(ushort(gp1.x & 0xFFFFu)), a0) + dot(quant_decode_fp4_u16(ushort(gp1.x >> 16)), a1)
                             + dot(quant_decode_fp4_u16(ushort(gp1.y & 0xFFFFu)), a2) + dot(quant_decode_fp4_u16(ushort(gp1.y >> 16)), a3);
                    half du1 = dot(quant_decode_fp4_u16(ushort(up1.x & 0xFFFFu)), a0) + dot(quant_decode_fp4_u16(ushort(up1.x >> 16)), a1)
                             + dot(quant_decode_fp4_u16(ushort(up1.y & 0xFFFFu)), a2) + dot(quant_decode_fp4_u16(ushort(up1.y >> 16)), a3);
                    ag1 = fma(float(dg1), float(kQuantFp8E4M3[gs1[g]]), ag1);
                    au1 = fma(float(du1), float(kQuantFp8E4M3[us1[g]]), au1);
                }
            }
            float g0v = ops_half_simd_sum(ag0) * ep.gate_scale2, u0v = ops_half_simd_sum(au0) * ep.up_scale2;
            if (sub_lane == 0u) mid[ulong(s0) * p.inter + r0] = half(ops_moe_act(g0v, u0v, p.act_mode, p.gate_cap, p.up_cap));
            if (v1) {
                float g1v = ops_half_simd_sum(ag1) * ep.gate_scale2, u1v = ops_half_simd_sum(au1) * ep.up_scale2;
                if (sub_lane == 0u) mid[ulong(s0) * p.inter + r1] = half(ops_moe_act(g1v, u1v, p.act_mode, p.gate_cap, p.up_cap));
            }
            return;
        }

        if (n == 2u) {
            uint r1 = r0 + 1u;
            bool v1 = r1 < p.inter;
            uint s0 = s_tg[0], s1 = s_tg[1], b0 = b_tg[0], b1 = b_tg[1];
            float ag00 = 0.0f, au00 = 0.0f, ag01 = 0.0f, au01 = 0.0f;
            float ag10 = 0.0f, au10 = 0.0f, ag11 = 0.0f, au11 = 0.0f;
            device const uint2 *gw0 = reinterpret_cast<device const uint2 *>(gb + ulong(r0) * rs);
            device const uint2 *gw1 = v1 ? reinterpret_cast<device const uint2 *>(gb + ulong(r1) * rs) : gw0;
            device const uchar *gs0 = gb + wb + ulong(r0) * ss;
            device const uchar *gs1 = v1 ? (gb + wb + ulong(r1) * ss) : gs0;
            device const uint2 *uw0 = reinterpret_cast<device const uint2 *>(ub + ulong(r0) * rs);
            device const uint2 *uw1 = v1 ? reinterpret_cast<device const uint2 *>(ub + ulong(r1) * rs) : uw0;
            device const uchar *us0 = ub + wb + ulong(r0) * ss;
            device const uchar *us1 = v1 ? (ub + wb + ulong(r1) * ss) : us0;
            for (uint g = sub_lane; g < ss; g += 16u) {
                uint xo = g * 4u;
                half4 a0 = xh4[b0 + xo + 0u], a1 = xh4[b0 + xo + 1u], a2 = xh4[b0 + xo + 2u], a3 = xh4[b0 + xo + 3u];
                half4 c0 = xh4[b1 + xo + 0u], c1 = xh4[b1 + xo + 1u], c2 = xh4[b1 + xo + 2u], c3 = xh4[b1 + xo + 3u];
                uint2 gp0 = gw0[g], up0 = uw0[g];
                float gsc0 = float(kQuantFp8E4M3[gs0[g]]), usc0 = float(kQuantFp8E4M3[us0[g]]);
                half4 g0a = quant_decode_fp4_u16(ushort(gp0.x & 0xFFFFu)), g0b = quant_decode_fp4_u16(ushort(gp0.x >> 16));
                half4 g0c = quant_decode_fp4_u16(ushort(gp0.y & 0xFFFFu)), g0d = quant_decode_fp4_u16(ushort(gp0.y >> 16));
                half4 u0a = quant_decode_fp4_u16(ushort(up0.x & 0xFFFFu)), u0b = quant_decode_fp4_u16(ushort(up0.x >> 16));
                half4 u0c = quant_decode_fp4_u16(ushort(up0.y & 0xFFFFu)), u0d = quant_decode_fp4_u16(ushort(up0.y >> 16));
                ag00 = fma(float(half(dot(g0a, a0) + dot(g0b, a1) + dot(g0c, a2) + dot(g0d, a3))), gsc0, ag00);
                au00 = fma(float(half(dot(u0a, a0) + dot(u0b, a1) + dot(u0c, a2) + dot(u0d, a3))), usc0, au00);
                ag01 = fma(float(half(dot(g0a, c0) + dot(g0b, c1) + dot(g0c, c2) + dot(g0d, c3))), gsc0, ag01);
                au01 = fma(float(half(dot(u0a, c0) + dot(u0b, c1) + dot(u0c, c2) + dot(u0d, c3))), usc0, au01);
                if (v1) {
                    uint2 gp1 = gw1[g], up1 = uw1[g];
                    float gsc1 = float(kQuantFp8E4M3[gs1[g]]), usc1 = float(kQuantFp8E4M3[us1[g]]);
                    half4 g1a = quant_decode_fp4_u16(ushort(gp1.x & 0xFFFFu)), g1b = quant_decode_fp4_u16(ushort(gp1.x >> 16));
                    half4 g1c = quant_decode_fp4_u16(ushort(gp1.y & 0xFFFFu)), g1d = quant_decode_fp4_u16(ushort(gp1.y >> 16));
                    half4 u1a = quant_decode_fp4_u16(ushort(up1.x & 0xFFFFu)), u1b = quant_decode_fp4_u16(ushort(up1.x >> 16));
                    half4 u1c = quant_decode_fp4_u16(ushort(up1.y & 0xFFFFu)), u1d = quant_decode_fp4_u16(ushort(up1.y >> 16));
                    ag10 = fma(float(half(dot(g1a, a0) + dot(g1b, a1) + dot(g1c, a2) + dot(g1d, a3))), gsc1, ag10);
                    au10 = fma(float(half(dot(u1a, a0) + dot(u1b, a1) + dot(u1c, a2) + dot(u1d, a3))), usc1, au10);
                    ag11 = fma(float(half(dot(g1a, c0) + dot(g1b, c1) + dot(g1c, c2) + dot(g1d, c3))), gsc1, ag11);
                    au11 = fma(float(half(dot(u1a, c0) + dot(u1b, c1) + dot(u1c, c2) + dot(u1d, c3))), usc1, au11);
                }
            }
            float g00v = ops_half_simd_sum(ag00) * ep.gate_scale2, u00v = ops_half_simd_sum(au00) * ep.up_scale2;
            float g01v = ops_half_simd_sum(ag01) * ep.gate_scale2, u01v = ops_half_simd_sum(au01) * ep.up_scale2;
            if (sub_lane == 0u) {
                mid[ulong(s0) * p.inter + r0] = half(ops_moe_act(g00v, u00v, p.act_mode, p.gate_cap, p.up_cap));
                mid[ulong(s1) * p.inter + r0] = half(ops_moe_act(g01v, u01v, p.act_mode, p.gate_cap, p.up_cap));
            }
            if (v1) {
                float g10v = ops_half_simd_sum(ag10) * ep.gate_scale2, u10v = ops_half_simd_sum(au10) * ep.up_scale2;
                float g11v = ops_half_simd_sum(ag11) * ep.gate_scale2, u11v = ops_half_simd_sum(au11) * ep.up_scale2;
                if (sub_lane == 0u) {
                    mid[ulong(s0) * p.inter + r1] = half(ops_moe_act(g10v, u10v, p.act_mode, p.gate_cap, p.up_cap));
                    mid[ulong(s1) * p.inter + r1] = half(ops_moe_act(g11v, u11v, p.act_mode, p.gate_cap, p.up_cap));
                }
            }
            return;
        }

        uint b0 = b_tg[0], b1 = b_tg[1];
        uint b2 = (n > 2u) ? b_tg[2] : b0;
        uint b3 = (n > 3u) ? b_tg[3] : b0;
        uint b4 = (n > 4u) ? b_tg[4] : b0;
        uint b5 = (n > 5u) ? b_tg[5] : b0;
        uint b6 = (n > 6u) ? b_tg[6] : b0;
        uint b7 = (n > 7u) ? b_tg[7] : b0;
        for (uint ri = 0u; ri < 2u; ++ri) {
            uint row = r0 + ri;
            if (row >= p.inter) break;
            device const uint2 *gw64 = reinterpret_cast<device const uint2 *>(gb + ulong(row) * rs);
            device const uchar *gs = gb + wb + ulong(row) * ss;
            device const uint2 *uw64 = reinterpret_cast<device const uint2 *>(ub + ulong(row) * rs);
            device const uchar *us = ub + wb + ulong(row) * ss;
            float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f, ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
            float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f, au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;
            for (uint g = sub_lane; g < ss; g += 16u) {
                uint2 gp = gw64[g], up = uw64[g];
                float gsc = float(kQuantFp8E4M3[gs[g]]), usc = float(kQuantFp8E4M3[us[g]]);
                half4 gw0 = quant_decode_fp4_u16(ushort(gp.x & 0xFFFFu)), gw1 = quant_decode_fp4_u16(ushort(gp.x >> 16));
                half4 gw2 = quant_decode_fp4_u16(ushort(gp.y & 0xFFFFu)), gw3 = quant_decode_fp4_u16(ushort(gp.y >> 16));
                half4 uw0 = quant_decode_fp4_u16(ushort(up.x & 0xFFFFu)), uw1 = quant_decode_fp4_u16(ushort(up.x >> 16));
                half4 uw2 = quant_decode_fp4_u16(ushort(up.y & 0xFFFFu)), uw3 = quant_decode_fp4_u16(ushort(up.y >> 16));
                uint xo = g * 4u;
                #define GUT8_STEP(K, BASE) do { \
                    half4 a0 = xh4[(BASE) + xo + 0u], a1 = xh4[(BASE) + xo + 1u]; \
                    half4 a2 = xh4[(BASE) + xo + 2u], a3 = xh4[(BASE) + xo + 3u]; \
                    half dg = dot(gw0, a0) + dot(gw1, a1) + dot(gw2, a2) + dot(gw3, a3); \
                    half du = dot(uw0, a0) + dot(uw1, a1) + dot(uw2, a2) + dot(uw3, a3); \
                    ag##K = fma(float(dg), gsc, ag##K); \
                    au##K = fma(float(du), usc, au##K); \
                } while (0)
                GUT8_STEP(0, b0);
                GUT8_STEP(1, b1);
                if (n > 2u) { GUT8_STEP(2, b2); }
                if (n > 3u) { GUT8_STEP(3, b3); }
                if (n > 4u) { GUT8_STEP(4, b4); }
                if (n > 5u) { GUT8_STEP(5, b5); }
                if (n > 6u) { GUT8_STEP(6, b6); }
                if (n > 7u) { GUT8_STEP(7, b7); }
                #undef GUT8_STEP
            }
            #define GUT8_STORE(K) do { \
                float gv = ops_half_simd_sum(ag##K) * ep.gate_scale2; \
                float uv = ops_half_simd_sum(au##K) * ep.up_scale2; \
                if (sub_lane == 0u) mid[ulong(s_tg[K]) * p.inter + row] = half(ops_moe_act(gv, uv, p.act_mode, p.gate_cap, p.up_cap)); \
            } while (0)
            GUT8_STORE(0);
            GUT8_STORE(1);
            if (n > 2u) { GUT8_STORE(2); }
            if (n > 3u) { GUT8_STORE(3); }
            if (n > 4u) { GUT8_STORE(4); }
            if (n > 5u) { GUT8_STORE(5); }
            if (n > 6u) { GUT8_STORE(6); }
            if (n > 7u) { GUT8_STORE(7); }
            #undef GUT8_STORE
        }
        return;
    }

    // MXFP8 & Affine4 (32-lane exact match with ops_moe_gate_up_act, up to 8 tokens in 1 weight read!)
    uint base_row = tgid.x * 16u + sg * 4u;
    if (base_row >= p.inter) return;
    uint b0 = b_tg[0];
    uint b1 = (n > 1u) ? b_tg[1] : b0;
    uint b2 = (n > 2u) ? b_tg[2] : b0;
    uint b3 = (n > 3u) ? b_tg[3] : b0;
    uint b4 = (n > 4u) ? b_tg[4] : b0;
    uint b5 = (n > 5u) ? b_tg[5] : b0;
    uint b6 = (n > 6u) ? b_tg[6] : b0;
    uint b7 = (n > 7u) ? b_tg[7] : b0;
    for (uint ri = 0u; ri < 4u; ++ri) {
        uint row = base_row + ri;
        if (row >= p.inter) break;
        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f, ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f, au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;
        if (p.fmt == 1u) {
            device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
            device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
            ulong wb = ulong(p.inter) * cols;
            device const uint4 *gw128 = reinterpret_cast<device const uint4 *>(gb + ulong(row) * cols);
            device const uchar *gs = gb + wb + ulong(row) * (cols >> 5);
            device const uint4 *uw128 = reinterpret_cast<device const uint4 *>(ub + ulong(row) * cols);
            device const uchar *us = ub + wb + ulong(row) * (cols >> 5);
            for (uint g = lane; g < (cols >> 5); g += 32u) {
                uint ge = uint(gs[g]), ue = uint(us[g]);
                float gsc = (ge == 0u) ? 5.8774718e-39f : as_type<float>(ge << 23);
                float usc = (ue == 0u) ? 5.8774718e-39f : as_type<float>(ue << 23);
                half dg0 = 0.0h, dg1 = 0.0h, dg2 = 0.0h, dg3 = 0.0h, dg4 = 0.0h, dg5 = 0.0h, dg6 = 0.0h, dg7 = 0.0h;
                half du0 = 0.0h, du1 = 0.0h, du2 = 0.0h, du3 = 0.0h, du4 = 0.0h, du5 = 0.0h, du6 = 0.0h, du7 = 0.0h;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 2u; ++j) {
                    uint4 gp = gw128[g * 2u + j], up = uw128[g * 2u + j];
                    half4 gw0 = quant_decode_fp8_u32(gp.x), gw1 = quant_decode_fp8_u32(gp.y);
                    half4 gw2 = quant_decode_fp8_u32(gp.z), gw3 = quant_decode_fp8_u32(gp.w);
                    half4 uw0 = quant_decode_fp8_u32(up.x), uw1 = quant_decode_fp8_u32(up.y);
                    half4 uw2 = quant_decode_fp8_u32(up.z), uw3 = quant_decode_fp8_u32(up.w);
                    uint xo = g * 8u + j * 4u;
                    #define GUM8_T8(K, BASE) do { \
                        half4 a0 = xh4[(BASE) + xo + 0u], a1 = xh4[(BASE) + xo + 1u]; \
                        half4 a2 = xh4[(BASE) + xo + 2u], a3 = xh4[(BASE) + xo + 3u]; \
                        dg##K += dot(gw0, a0) + dot(gw1, a1) + dot(gw2, a2) + dot(gw3, a3); \
                        du##K += dot(uw0, a0) + dot(uw1, a1) + dot(uw2, a2) + dot(uw3, a3); \
                    } while (0)
                    GUM8_T8(0, b0);
                    if (n > 1u) { GUM8_T8(1, b1); }
                    if (n > 2u) { GUM8_T8(2, b2); }
                    if (n > 3u) { GUM8_T8(3, b3); }
                    if (n > 4u) { GUM8_T8(4, b4); }
                    if (n > 5u) { GUM8_T8(5, b5); }
                    if (n > 6u) { GUM8_T8(6, b6); }
                    if (n > 7u) { GUM8_T8(7, b7); }
                    #undef GUM8_T8
                }
                ag0 = fma(float(dg0), gsc, ag0); au0 = fma(float(du0), usc, au0);
                if (n > 1u) { ag1 = fma(float(dg1), gsc, ag1); au1 = fma(float(du1), usc, au1); }
                if (n > 2u) { ag2 = fma(float(dg2), gsc, ag2); au2 = fma(float(du2), usc, au2); }
                if (n > 3u) { ag3 = fma(float(dg3), gsc, ag3); au3 = fma(float(du3), usc, au3); }
                if (n > 4u) { ag4 = fma(float(dg4), gsc, ag4); au4 = fma(float(du4), usc, au4); }
                if (n > 5u) { ag5 = fma(float(dg5), gsc, ag5); au5 = fma(float(du5), usc, au5); }
                if (n > 6u) { ag6 = fma(float(dg6), gsc, ag6); au6 = fma(float(du6), usc, au6); }
                if (n > 7u) { ag7 = fma(float(dg7), gsc, ag7); au7 = fma(float(du7), usc, au7); }
            }
        } else {
            device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
            device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
            ulong wb = ulong(p.inter) * (cols >> 1);
            ulong sb = ulong(p.inter) * (cols >> 6) * 2u;
            device const uint *gw = reinterpret_cast<device const uint *>(gb + ulong(row) * (cols >> 1));
            device const ushort *gs = reinterpret_cast<device const ushort *>(gb + wb) + ulong(row) * (cols >> 6);
            device const ushort *gbi = reinterpret_cast<device const ushort *>(gb + wb + sb) + ulong(row) * (cols >> 6);
            device const uint *uw = reinterpret_cast<device const uint *>(ub + ulong(row) * (cols >> 1));
            device const ushort *us = reinterpret_cast<device const ushort *>(ub + wb) + ulong(row) * (cols >> 6);
            device const ushort *ubi = reinterpret_cast<device const ushort *>(ub + wb + sb) + ulong(row) * (cols >> 6);
            for (uint col = 0u; col < cols; col += 256u) {
                if (col + lane * 8u < cols) {
                    uint wi = (col >> 3) + lane;
                    uint gi = (col >> 6) + (lane >> 3);
                    uint gp = gw[wi], up = uw[wi];
                    float gsc = unpack_bf16_1(gs[gi]), gbv = unpack_bf16_1(gbi[gi]);
                    float usc = unpack_bf16_1(us[gi]), ubv = unpack_bf16_1(ubi[gi]);
                    half4 ga = half4(gp & 15u, (gp >> 4) & 15u, (gp >> 8) & 15u, (gp >> 12) & 15u) * half(gsc) + half(gbv);
                    half4 gb4 = half4((gp >> 16) & 15u, (gp >> 20) & 15u, (gp >> 24) & 15u, gp >> 28) * half(gsc) + half(gbv);
                    half4 ua = half4(up & 15u, (up >> 4) & 15u, (up >> 8) & 15u, (up >> 12) & 15u) * half(usc) + half(ubv);
                    half4 ub4 = half4((up >> 16) & 15u, (up >> 20) & 15u, (up >> 24) & 15u, up >> 28) * half(usc) + half(ubv);
                    uint xo = wi * 2u;
                    #define GUA_T8(K, BASE) do { \
                        half4 xa = xh4[(BASE) + xo], xb = xh4[(BASE) + xo + 1u]; \
                        ag##K += float(dot(ga, xa) + dot(gb4, xb)); \
                        au##K += float(dot(ua, xa) + dot(ub4, xb)); \
                    } while (0)
                    GUA_T8(0, b0);
                    if (n > 1u) { GUA_T8(1, b1); }
                    if (n > 2u) { GUA_T8(2, b2); }
                    if (n > 3u) { GUA_T8(3, b3); }
                    if (n > 4u) { GUA_T8(4, b4); }
                    if (n > 5u) { GUA_T8(5, b5); }
                    if (n > 6u) { GUA_T8(6, b6); }
                    if (n > 7u) { GUA_T8(7, b7); }
                    #undef GUA_T8
                }
            }
        }
        #define GUM_ST8(K) do { \
            float gv = simd_sum(ag##K) * ep.gate_scale2; \
            float uv = simd_sum(au##K) * ep.up_scale2; \
            if (lane == 0u) mid[ulong(s_tg[K]) * p.inter + row] = half(ops_moe_act(gv, uv, p.act_mode, p.gate_cap, p.up_cap)); \
        } while (0)
        GUM_ST8(0);
        if (n > 1u) { GUM_ST8(1); }
        if (n > 2u) { GUM_ST8(2); }
        if (n > 3u) { GUM_ST8(3); }
        if (n > 4u) { GUM_ST8(4); }
        if (n > 5u) { GUM_ST8(5); }
        if (n > 6u) { GUM_ST8(6); }
        if (n > 7u) { GUM_ST8(7); }
        #undef GUM_ST8
    }
}

// Medium-batch grouped MoE down_proj (tile_m = 8, n <= 8, 16-lane NVFP4 coalescing!).
kernel void ops_moe_grouped_down_t8(device const half *mid [[buffer(0)]],
                                    device const uint *sorted_slots [[buffer(1)]],
                                    device const float *top_wts [[buffer(2)]],
                                    device const OpsMoeBucket *buckets [[buffer(3)]],
                                    device const OpsMoePlanePtr *planes [[buffer(4)]],
                                    device float *slot_out_f [[buffer(5)]],
                                    constant OpsMoeParams &p [[buffer(6)]],
                                    device const uint *bucket_meta [[buffer(7)]],
                                    uint2 tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
    uint n_bkts = (p.fixed_buckets > 0u) ? p.fixed_buckets : bucket_meta[0];
    if (tgid.y >= n_bkts) return;
    OpsMoeBucket bk = buckets[tgid.y];
    uint n = min(bk.len, 8u);
    if (n == 0u) return;

    threadgroup uint s_tg[8];
    threadgroup uint m_tg[8];
    threadgroup float sc_tg[8];
    uint cols = p.inter;
    uint cols4 = cols >> 2;
    OpsMoePlanePtr ep = planes[bk.expert_id];
    if (tid < n) {
        uint s = sorted_slots[bk.start + tid];
        s_tg[tid] = s;
        m_tg[tid] = s * cols4;
        sc_tg[tid] = top_wts[s] * ep.down_scale2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const half4 *m4p = reinterpret_cast<device const half4 *>(mid);

    if (p.fmt == 0u) {
        uint sub_sg = lane >> 4;
        uint sub_lane = lane & 15u;
        uint r0 = tgid.x * 16u + sg * 4u + sub_sg * 2u;
        if (r0 >= p.hidden) return;
        device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
        ulong wb = ulong(p.hidden) * (cols >> 1);
        uint rs = cols >> 1, ss = cols >> 4;

        if (n == 1u) {
            uint r1 = r0 + 1u;
            bool v1 = r1 < p.hidden;
            uint s0 = s_tg[0], m0 = m_tg[0];
            float sc_out = sc_tg[0];
            float a0 = 0.0f, a1 = 0.0f;
            device const uint2 *w0 = reinterpret_cast<device const uint2 *>(db + ulong(r0) * rs);
            device const uint2 *w1 = v1 ? reinterpret_cast<device const uint2 *>(db + ulong(r1) * rs) : w0;
            device const uchar *sc0 = db + wb + ulong(r0) * ss;
            device const uchar *sc1 = v1 ? (db + wb + ulong(r1) * ss) : sc0;
            for (uint g = sub_lane; g < ss; g += 16u) {
                uint mo = g * 4u;
                half4 x0 = m4p[m0 + mo + 0u], x1 = m4p[m0 + mo + 1u], x2 = m4p[m0 + mo + 2u], x3 = m4p[m0 + mo + 3u];
                uint2 p0 = w0[g];
                half d0 = dot(quant_decode_fp4_u16(ushort(p0.x & 0xFFFFu)), x0) + dot(quant_decode_fp4_u16(ushort(p0.x >> 16)), x1)
                        + dot(quant_decode_fp4_u16(ushort(p0.y & 0xFFFFu)), x2) + dot(quant_decode_fp4_u16(ushort(p0.y >> 16)), x3);
                a0 = fma(float(d0), float(kQuantFp8E4M3[sc0[g]]), a0);
                if (v1) {
                    uint2 p1 = w1[g];
                    half d1 = dot(quant_decode_fp4_u16(ushort(p1.x & 0xFFFFu)), x0) + dot(quant_decode_fp4_u16(ushort(p1.x >> 16)), x1)
                            + dot(quant_decode_fp4_u16(ushort(p1.y & 0xFFFFu)), x2) + dot(quant_decode_fp4_u16(ushort(p1.y >> 16)), x3);
                    a1 = fma(float(d1), float(kQuantFp8E4M3[sc1[g]]), a1);
                }
            }
            float v0 = ops_half_simd_sum(a0) * sc_out;
            float v1o = v1 ? (ops_half_simd_sum(a1) * sc_out) : 0.0f;
            if (sub_lane == 0u) {
                ulong dst = ulong(s0) * p.hidden + r0;
                slot_out_f[dst] = v0;
                if (v1) slot_out_f[dst + 1u] = v1o;
            }
            return;
        }

        if (n == 2u) {
            uint r1 = r0 + 1u;
            bool v1 = r1 < p.hidden;
            uint s0 = s_tg[0], s1 = s_tg[1], m0 = m_tg[0], m1 = m_tg[1];
            float sc0o = sc_tg[0], sc1o = sc_tg[1];
            float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
            device const uint2 *w0 = reinterpret_cast<device const uint2 *>(db + ulong(r0) * rs);
            device const uint2 *w1 = v1 ? reinterpret_cast<device const uint2 *>(db + ulong(r1) * rs) : w0;
            device const uchar *sc0 = db + wb + ulong(r0) * ss;
            device const uchar *sc1 = v1 ? (db + wb + ulong(r1) * ss) : sc0;
            for (uint g = sub_lane; g < ss; g += 16u) {
                uint mo = g * 4u;
                half4 x0 = m4p[m0 + mo + 0u], x1 = m4p[m0 + mo + 1u], x2 = m4p[m0 + mo + 2u], x3 = m4p[m0 + mo + 3u];
                half4 y0 = m4p[m1 + mo + 0u], y1 = m4p[m1 + mo + 1u], y2 = m4p[m1 + mo + 2u], y3 = m4p[m1 + mo + 3u];
                uint2 p0 = w0[g];
                float dsc0 = float(kQuantFp8E4M3[sc0[g]]);
                half4 w0a = quant_decode_fp4_u16(ushort(p0.x & 0xFFFFu)), w0b = quant_decode_fp4_u16(ushort(p0.x >> 16));
                half4 w0c = quant_decode_fp4_u16(ushort(p0.y & 0xFFFFu)), w0d = quant_decode_fp4_u16(ushort(p0.y >> 16));
                a00 = fma(float(half(dot(w0a, x0) + dot(w0b, x1) + dot(w0c, x2) + dot(w0d, x3))), dsc0, a00);
                a01 = fma(float(half(dot(w0a, y0) + dot(w0b, y1) + dot(w0c, y2) + dot(w0d, y3))), dsc0, a01);
                if (v1) {
                    uint2 p1 = w1[g];
                    float dsc1 = float(kQuantFp8E4M3[sc1[g]]);
                    half4 w1a = quant_decode_fp4_u16(ushort(p1.x & 0xFFFFu)), w1b = quant_decode_fp4_u16(ushort(p1.x >> 16));
                    half4 w1c = quant_decode_fp4_u16(ushort(p1.y & 0xFFFFu)), w1d = quant_decode_fp4_u16(ushort(p1.y >> 16));
                    a10 = fma(float(half(dot(w1a, x0) + dot(w1b, x1) + dot(w1c, x2) + dot(w1d, x3))), dsc1, a10);
                    a11 = fma(float(half(dot(w1a, y0) + dot(w1b, y1) + dot(w1c, y2) + dot(w1d, y3))), dsc1, a11);
                }
            }
            float v00 = ops_half_simd_sum(a00) * sc0o, v01 = ops_half_simd_sum(a01) * sc1o;
            float v10 = v1 ? (ops_half_simd_sum(a10) * sc0o) : 0.0f;
            float v11 = v1 ? (ops_half_simd_sum(a11) * sc1o) : 0.0f;
            if (sub_lane == 0u) {
                ulong d0 = ulong(s0) * p.hidden + r0;
                ulong d1 = ulong(s1) * p.hidden + r0;
                slot_out_f[d0] = v00; slot_out_f[d1] = v01;
                if (v1) { slot_out_f[d0 + 1u] = v10; slot_out_f[d1 + 1u] = v11; }
            }
            return;
        }

        uint m0 = m_tg[0], m1 = m_tg[1];
        uint m2 = (n > 2u) ? m_tg[2] : m0;
        uint m3 = (n > 3u) ? m_tg[3] : m0;
        uint m4 = (n > 4u) ? m_tg[4] : m0;
        uint m5 = (n > 5u) ? m_tg[5] : m0;
        uint m6 = (n > 6u) ? m_tg[6] : m0;
        uint m7 = (n > 7u) ? m_tg[7] : m0;
        for (uint ri = 0u; ri < 2u; ++ri) {
            uint row = r0 + ri;
            if (row >= p.hidden) break;
            device const uint2 *dw64 = reinterpret_cast<device const uint2 *>(db + ulong(row) * rs);
            device const uchar *ds = db + wb + ulong(row) * ss;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            for (uint g = sub_lane; g < ss; g += 16u) {
                uint2 dp = dw64[g];
                float dsc = float(kQuantFp8E4M3[ds[g]]);
                half4 w0 = quant_decode_fp4_u16(ushort(dp.x & 0xFFFFu)), w1 = quant_decode_fp4_u16(ushort(dp.x >> 16));
                half4 w2 = quant_decode_fp4_u16(ushort(dp.y & 0xFFFFu)), w3 = quant_decode_fp4_u16(ushort(dp.y >> 16));
                uint mo = g * 4u;
                #define DNT8_STEP(K, BASE) do { \
                    half d = dot(w0, m4p[(BASE) + mo + 0u]) + dot(w1, m4p[(BASE) + mo + 1u]) \
                           + dot(w2, m4p[(BASE) + mo + 2u]) + dot(w3, m4p[(BASE) + mo + 3u]); \
                    a##K = fma(float(d), dsc, a##K); \
                } while (0)
                DNT8_STEP(0, m0);
                DNT8_STEP(1, m1);
                if (n > 2u) { DNT8_STEP(2, m2); }
                if (n > 3u) { DNT8_STEP(3, m3); }
                if (n > 4u) { DNT8_STEP(4, m4); }
                if (n > 5u) { DNT8_STEP(5, m5); }
                if (n > 6u) { DNT8_STEP(6, m6); }
                if (n > 7u) { DNT8_STEP(7, m7); }
                #undef DNT8_STEP
            }
            #define DNT8_ST(K) do { \
                float v = ops_half_simd_sum(a##K) * sc_tg[K]; \
                if (sub_lane == 0u) slot_out_f[ulong(s_tg[K]) * p.hidden + row] = v; \
            } while (0)
            DNT8_ST(0);
            DNT8_ST(1);
            if (n > 2u) { DNT8_ST(2); }
            if (n > 3u) { DNT8_ST(3); }
            if (n > 4u) { DNT8_ST(4); }
            if (n > 5u) { DNT8_ST(5); }
            if (n > 6u) { DNT8_ST(6); }
            if (n > 7u) { DNT8_ST(7); }
            #undef DNT8_ST
        }
        return;
    }

    // MXFP8 & Affine4 (32-lane exact match with ops_moe_down_combine_par, up to 8 tokens in 1 weight read!)
    uint base_row = tgid.x * 16u + sg * 4u;
    if (base_row >= p.hidden) return;
    uint m0 = m_tg[0];
    uint m1 = (n > 1u) ? m_tg[1] : m0;
    uint m2 = (n > 2u) ? m_tg[2] : m0;
    uint m3 = (n > 3u) ? m_tg[3] : m0;
    uint m4 = (n > 4u) ? m_tg[4] : m0;
    uint m5 = (n > 5u) ? m_tg[5] : m0;
    uint m6 = (n > 6u) ? m_tg[6] : m0;
    uint m7 = (n > 7u) ? m_tg[7] : m0;
    for (uint ri = 0u; ri < 4u; ++ri) {
        uint row = base_row + ri;
        if (row >= p.hidden) break;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        if (p.fmt == 1u) {
            device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
            ulong wb = ulong(p.hidden) * cols;
            device const uint4 *dw128 = reinterpret_cast<device const uint4 *>(db + ulong(row) * cols);
            device const uchar *ds = db + wb + ulong(row) * (cols >> 5);
            for (uint g = lane; g < (cols >> 5); g += 32u) {
                uint de = uint(ds[g]);
                float dsc = (de == 0u) ? 5.8774718e-39f : as_type<float>(de << 23);
                half d0 = 0.0h, d1 = 0.0h, d2 = 0.0h, d3 = 0.0h, d4 = 0.0h, d5 = 0.0h, d6 = 0.0h, d7 = 0.0h;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 2u; ++j) {
                    uint4 dp = dw128[g * 2u + j];
                    half4 w0 = quant_decode_fp8_u32(dp.x), w1 = quant_decode_fp8_u32(dp.y);
                    half4 w2 = quant_decode_fp8_u32(dp.z), w3 = quant_decode_fp8_u32(dp.w);
                    uint mo = g * 8u + j * 4u;
                    #define DNM8_T8(K, BASE) do { \
                        d##K += dot(w0, m4p[(BASE) + mo + 0u]) + dot(w1, m4p[(BASE) + mo + 1u]) \
                              + dot(w2, m4p[(BASE) + mo + 2u]) + dot(w3, m4p[(BASE) + mo + 3u]); \
                    } while (0)
                    DNM8_T8(0, m0);
                    if (n > 1u) { DNM8_T8(1, m1); }
                    if (n > 2u) { DNM8_T8(2, m2); }
                    if (n > 3u) { DNM8_T8(3, m3); }
                    if (n > 4u) { DNM8_T8(4, m4); }
                    if (n > 5u) { DNM8_T8(5, m5); }
                    if (n > 6u) { DNM8_T8(6, m6); }
                    if (n > 7u) { DNM8_T8(7, m7); }
                    #undef DNM8_T8
                }
                a0 = fma(float(d0), dsc, a0);
                if (n > 1u) a1 = fma(float(d1), dsc, a1);
                if (n > 2u) a2 = fma(float(d2), dsc, a2);
                if (n > 3u) a3 = fma(float(d3), dsc, a3);
                if (n > 4u) a4 = fma(float(d4), dsc, a4);
                if (n > 5u) a5 = fma(float(d5), dsc, a5);
                if (n > 6u) a6 = fma(float(d6), dsc, a6);
                if (n > 7u) a7 = fma(float(d7), dsc, a7);
            }
        } else {
            device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
            ulong wb = ulong(p.hidden) * (cols >> 1);
            ulong sb = ulong(p.hidden) * (cols >> 6) * 2u;
            device const uint *dw = reinterpret_cast<device const uint *>(db + ulong(row) * (cols >> 1));
            device const ushort *ds = reinterpret_cast<device const ushort *>(db + wb) + ulong(row) * (cols >> 6);
            device const ushort *dbi = reinterpret_cast<device const ushort *>(db + wb + sb) + ulong(row) * (cols >> 6);
            for (uint col = 0u; col < cols; col += 256u) {
                if (col + lane * 8u < cols) {
                    uint wi = (col >> 3) + lane;
                    uint gi = (col >> 6) + (lane >> 3);
                    uint dp = dw[wi];
                    float sc = unpack_bf16_1(ds[gi]), bi = unpack_bf16_1(dbi[gi]);
                    half4 wa = half4(dp & 15u, (dp >> 4) & 15u, (dp >> 8) & 15u, (dp >> 12) & 15u) * half(sc) + half(bi);
                    half4 wb4 = half4((dp >> 16) & 15u, (dp >> 20) & 15u, (dp >> 24) & 15u, dp >> 28) * half(sc) + half(bi);
                    uint mo = wi * 2u;
                    a0 += float(dot(wa, m4p[m0 + mo]) + dot(wb4, m4p[m0 + mo + 1u]));
                    if (n > 1u) a1 += float(dot(wa, m4p[m1 + mo]) + dot(wb4, m4p[m1 + mo + 1u]));
                    if (n > 2u) a2 += float(dot(wa, m4p[m2 + mo]) + dot(wb4, m4p[m2 + mo + 1u]));
                    if (n > 3u) a3 += float(dot(wa, m4p[m3 + mo]) + dot(wb4, m4p[m3 + mo + 1u]));
                    if (n > 4u) a4 += float(dot(wa, m4p[m4 + mo]) + dot(wb4, m4p[m4 + mo + 1u]));
                    if (n > 5u) a5 += float(dot(wa, m4p[m5 + mo]) + dot(wb4, m4p[m5 + mo + 1u]));
                    if (n > 6u) a6 += float(dot(wa, m4p[m6 + mo]) + dot(wb4, m4p[m6 + mo + 1u]));
                    if (n > 7u) a7 += float(dot(wa, m4p[m7 + mo]) + dot(wb4, m4p[m7 + mo + 1u]));
                }
            }
        }
        #define DNM_ST8(K) do { \
            float v = simd_sum(a##K) * sc_tg[K]; \
            if (lane == 0u) slot_out_f[ulong(s_tg[K]) * p.hidden + row] = v; \
        } while (0)
        DNM_ST8(0);
        if (n > 1u) { DNM_ST8(1); }
        if (n > 2u) { DNM_ST8(2); }
        if (n > 3u) { DNM_ST8(3); }
        if (n > 4u) { DNM_ST8(4); }
        if (n > 5u) { DNM_ST8(5); }
        if (n > 6u) { DNM_ST8(6); }
        if (n > 7u) { DNM_ST8(7); }
        #undef DNM_ST8
    }
}

// ============================================================================
// Modular 4-Tier 16-Lane 128B/256B Coalesced Register-Resident Small-Batch MoE (count = 2..=16)
// Shared across NVFP4 (FMT=0) and MXFP8 (FMT=1) on BOTH Metal 4.1 and Metal 3.2!
// - 16 lanes/row: 16 x uint2 (128B NVFP4) / 16 x uint4 (256B MXFP8) full Apple GPU cache-line reads!
// - 2 x uint4 (16B) vectorized FP16 activation loads -> half the LSU activation load instructions!
// - Zero duplicate expert weight reads across count = 2..=16 (tile_m = 20u -> 1 bucket/expert):
//   * Tier 0 (s2,  len 1..2): 2 rows/half-SIMD (16 rows/TG), 4..8 float acc regs
//   * Tier 1 (s4,  len 3..4): 1 row/half-SIMD  (8 rows/TG),  4..8 float acc regs
//   * Tier 2 (s8,  len 5..8): split gate/up (4 rows/TG) & down (8 rows/TG), ONLY 8 float acc regs!
//   * Tier 3 (s16, len 9..16): split gate/up (4 rows/TG) & down (8 rows/TG), ONLY 16 float acc regs!
// - Identical 16-lane ops_moe_load_16w + ops_half_simd_sum as ops_moe_gate_up_act / down_combine_par
//   -> 0.000e0 bit-exact parity across count = 1 (moe_run_decode_fused) and count = 2..=16!
// ============================================================================
template<int FMT>
static inline void ops_moe_gu_reg_s2_impl(device const uchar *x_raw,
                                          device const uint *sorted_slots,
                                          device const OpsMoeBucket *buckets,
                                          device const OpsMoePlanePtr *planes,
                                          device half *mid,
                                          constant OpsMoeParams &p,
                                          device const uint *bucket_meta,
                                          threadgroup uint *s_tg,
                                          threadgroup uint *b_tg,
                                          uint2 tgid, uint tid, uint lane, uint sg) {
    uint nb = bucket_meta[0];
    if (tgid.y >= nb) return;
    OpsMoeBucket bk = buckets[tgid.y];
    uint n = min(bk.len, 2u);
    if (n == 0u) return;

    uint cols = p.hidden;
    uint cols8 = cols >> 3;
    if (tid < n) {
        uint s = sorted_slots[bk.start + tid];
        s_tg[tid] = s;
        b_tg[tid] = (s / p.top_k) * cols8;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    OpsMoePlanePtr ep = planes[bk.expert_id];
    device const uint4 *x128 = reinterpret_cast<device const uint4 *>(x_raw);
    uint sub_sg = lane >> 4;
    uint sub_lane = lane & 15u;
    uint r0 = tgid.x * 16u + sg * 4u + sub_sg * 2u;
    if (r0 >= p.inter) return;
    uint r1 = r0 + 1u;
    bool v1 = (r1 < p.inter);
    device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
    device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
    ulong wb = (FMT == 0) ? (ulong(p.inter) * (cols >> 1)) : (ulong(p.inter) * cols);
    uint ss = cols >> 4;

    if (n == 1u) {
        uint s0 = s_tg[0], b0 = b_tg[0];
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        for (uint g = sub_lane; g < ss; g += 16u) {
            uint xo2 = g * 2u;
            uint4 p0 = x128[b0 + xo2 + 0u], p1 = x128[b0 + xo2 + 1u];
            half4 a0 = as_type<half4>(p0.xy), a1 = as_type<half4>(p0.zw);
            half4 a2 = as_type<half4>(p1.xy), a3 = as_type<half4>(p1.zw);
            half4 w0, w1, w2, w3; float sc;
            ops_moe_load_16w<FMT>(gb, wb, r0, cols, g, w0, w1, w2, w3, sc);
            ag0 = fma(float(half(dot(w0, a0) + dot(w1, a1) + dot(w2, a2) + dot(w3, a3))), sc, ag0);
            ops_moe_load_16w<FMT>(ub, wb, r0, cols, g, w0, w1, w2, w3, sc);
            au0 = fma(float(half(dot(w0, a0) + dot(w1, a1) + dot(w2, a2) + dot(w3, a3))), sc, au0);
            if (v1) {
                ops_moe_load_16w<FMT>(gb, wb, r1, cols, g, w0, w1, w2, w3, sc);
                ag1 = fma(float(half(dot(w0, a0) + dot(w1, a1) + dot(w2, a2) + dot(w3, a3))), sc, ag1);
                ops_moe_load_16w<FMT>(ub, wb, r1, cols, g, w0, w1, w2, w3, sc);
                au1 = fma(float(half(dot(w0, a0) + dot(w1, a1) + dot(w2, a2) + dot(w3, a3))), sc, au1);
            }
        }
        float g0v = ops_half_simd_sum(ag0) * ep.gate_scale2, u0v = ops_half_simd_sum(au0) * ep.up_scale2;
        if (sub_lane == 0u) mid[ulong(s0) * p.inter + r0] = half(ops_moe_act(g0v, u0v, p.act_mode, p.gate_cap, p.up_cap));
        if (v1) {
            float g1v = ops_half_simd_sum(ag1) * ep.gate_scale2, u1v = ops_half_simd_sum(au1) * ep.up_scale2;
            if (sub_lane == 0u) mid[ulong(s0) * p.inter + r1] = half(ops_moe_act(g1v, u1v, p.act_mode, p.gate_cap, p.up_cap));
        }
    } else {
        uint s0 = s_tg[0], s1 = s_tg[1], b0 = b_tg[0], b1 = b_tg[1];
        float ag00 = 0.0f, au00 = 0.0f, ag01 = 0.0f, au01 = 0.0f;
        float ag10 = 0.0f, au10 = 0.0f, ag11 = 0.0f, au11 = 0.0f;
        for (uint g = sub_lane; g < ss; g += 16u) {
            uint xo2 = g * 2u;
            uint4 p0 = x128[b0 + xo2 + 0u], p1 = x128[b0 + xo2 + 1u];
            half4 a0 = as_type<half4>(p0.xy), a1 = as_type<half4>(p0.zw);
            half4 a2 = as_type<half4>(p1.xy), a3 = as_type<half4>(p1.zw);
            uint4 q0 = x128[b1 + xo2 + 0u], q1 = x128[b1 + xo2 + 1u];
            half4 c0 = as_type<half4>(q0.xy), c1 = as_type<half4>(q0.zw);
            half4 c2 = as_type<half4>(q1.xy), c3 = as_type<half4>(q1.zw);
            half4 w0, w1, w2, w3; float sc;
            ops_moe_load_16w<FMT>(gb, wb, r0, cols, g, w0, w1, w2, w3, sc);
            ag00 = fma(float(half(dot(w0, a0) + dot(w1, a1) + dot(w2, a2) + dot(w3, a3))), sc, ag00);
            ag01 = fma(float(half(dot(w0, c0) + dot(w1, c1) + dot(w2, c2) + dot(w3, c3))), sc, ag01);
            ops_moe_load_16w<FMT>(ub, wb, r0, cols, g, w0, w1, w2, w3, sc);
            au00 = fma(float(half(dot(w0, a0) + dot(w1, a1) + dot(w2, a2) + dot(w3, a3))), sc, au00);
            au01 = fma(float(half(dot(w0, c0) + dot(w1, c1) + dot(w2, c2) + dot(w3, c3))), sc, au01);
            if (v1) {
                ops_moe_load_16w<FMT>(gb, wb, r1, cols, g, w0, w1, w2, w3, sc);
                ag10 = fma(float(half(dot(w0, a0) + dot(w1, a1) + dot(w2, a2) + dot(w3, a3))), sc, ag10);
                ag11 = fma(float(half(dot(w0, c0) + dot(w1, c1) + dot(w2, c2) + dot(w3, c3))), sc, ag11);
                ops_moe_load_16w<FMT>(ub, wb, r1, cols, g, w0, w1, w2, w3, sc);
                au10 = fma(float(half(dot(w0, a0) + dot(w1, a1) + dot(w2, a2) + dot(w3, a3))), sc, au10);
                au11 = fma(float(half(dot(w0, c0) + dot(w1, c1) + dot(w2, c2) + dot(w3, c3))), sc, au11);
            }
        }
        float g00v = ops_half_simd_sum(ag00) * ep.gate_scale2, u00v = ops_half_simd_sum(au00) * ep.up_scale2;
        float g01v = ops_half_simd_sum(ag01) * ep.gate_scale2, u01v = ops_half_simd_sum(au01) * ep.up_scale2;
        if (sub_lane == 0u) {
            mid[ulong(s0) * p.inter + r0] = half(ops_moe_act(g00v, u00v, p.act_mode, p.gate_cap, p.up_cap));
            mid[ulong(s1) * p.inter + r0] = half(ops_moe_act(g01v, u01v, p.act_mode, p.gate_cap, p.up_cap));
        }
        if (v1) {
            float g10v = ops_half_simd_sum(ag10) * ep.gate_scale2, u10v = ops_half_simd_sum(au10) * ep.up_scale2;
            float g11v = ops_half_simd_sum(ag11) * ep.gate_scale2, u11v = ops_half_simd_sum(au11) * ep.up_scale2;
            if (sub_lane == 0u) {
                mid[ulong(s0) * p.inter + r1] = half(ops_moe_act(g10v, u10v, p.act_mode, p.gate_cap, p.up_cap));
                mid[ulong(s1) * p.inter + r1] = half(ops_moe_act(g11v, u11v, p.act_mode, p.gate_cap, p.up_cap));
            }
        }
    }
}

template<int FMT>
static inline void ops_moe_gu_reg_s4_impl(device const uchar *x_raw,
                                          device const uint *sorted_slots,
                                          device const OpsMoeBucket *buckets,
                                          device const OpsMoePlanePtr *planes,
                                          device half *mid,
                                          constant OpsMoeParams &p,
                                          device const uint *bucket_meta,
                                          threadgroup uint *s_tg,
                                          threadgroup uint *b_tg,
                                          uint2 tgid, uint tid, uint lane, uint sg) {
    uint b_off = bucket_meta[0];
    uint nb = bucket_meta[1];
    if (tgid.y >= nb) return;
    OpsMoeBucket bk = buckets[b_off + tgid.y];
    uint n = min(bk.len, 4u);
    if (n == 0u) return;

    uint cols = p.hidden;
    uint cols8 = cols >> 3;
    if (tid < n) {
        uint s = sorted_slots[bk.start + tid];
        s_tg[tid] = s;
        b_tg[tid] = (s / p.top_k) * cols8;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    OpsMoePlanePtr ep = planes[bk.expert_id];
    device const uint4 *x128 = reinterpret_cast<device const uint4 *>(x_raw);
    uint sub_sg = lane >> 4;
    uint sub_lane = lane & 15u;
    uint row = tgid.x * 8u + sg * 2u + sub_sg;
    if (row >= p.inter) return;
    device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
    device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
    ulong wb = (FMT == 0) ? (ulong(p.inter) * (cols >> 1)) : (ulong(p.inter) * cols);
    uint ss = cols >> 4;
    uint b0 = b_tg[0], b1 = (n > 1u) ? b_tg[1] : b0, b2 = (n > 2u) ? b_tg[2] : b0, b3 = (n > 3u) ? b_tg[3] : b0;

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
    for (uint g = sub_lane; g < ss; g += 16u) {
        uint xo2 = g * 2u;
        half4 gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3;
        float gsc, usc;
        ops_moe_load_16w<FMT>(gb, wb, row, cols, g, gw0, gw1, gw2, gw3, gsc);
        ops_moe_load_16w<FMT>(ub, wb, row, cols, g, uw0, uw1, uw2, uw3, usc);
        #define GUS4_STEP(K, BASE) do { \
            uint4 p0 = x128[(BASE) + xo2 + 0u], p1 = x128[(BASE) + xo2 + 1u]; \
            half4 a0 = as_type<half4>(p0.xy), a1 = as_type<half4>(p0.zw); \
            half4 a2 = as_type<half4>(p1.xy), a3 = as_type<half4>(p1.zw); \
            ag##K = fma(float(half(dot(gw0, a0) + dot(gw1, a1) + dot(gw2, a2) + dot(gw3, a3))), gsc, ag##K); \
            au##K = fma(float(half(dot(uw0, a0) + dot(uw1, a1) + dot(uw2, a2) + dot(uw3, a3))), usc, au##K); \
        } while (0)
        GUS4_STEP(0, b0);
        if (n > 1u) { GUS4_STEP(1, b1); }
        if (n > 2u) { GUS4_STEP(2, b2); }
        if (n > 3u) { GUS4_STEP(3, b3); }
        #undef GUS4_STEP
    }
    #define GUS4_ST(K) do { \
        float gv = ops_half_simd_sum(ag##K) * ep.gate_scale2; \
        float uv = ops_half_simd_sum(au##K) * ep.up_scale2; \
        if (sub_lane == 0u) mid[ulong(s_tg[K]) * p.inter + row] = half(ops_moe_act(gv, uv, p.act_mode, p.gate_cap, p.up_cap)); \
    } while (0)
    GUS4_ST(0);
    if (n > 1u) { GUS4_ST(1); }
    if (n > 2u) { GUS4_ST(2); }
    if (n > 3u) { GUS4_ST(3); }
    #undef GUS4_ST
}

// Tier-2 split-gate/up 16-lane 8-token register-resident MoE (len 5..8, ONLY 8 float acc regs -> 2x occupancy vs s16!).
template<int FMT>
static inline void ops_moe_gu_reg_s8_impl(device const uchar *x_raw,
                                          device const uint *sorted_slots,
                                          device const OpsMoeBucket *buckets,
                                          device const OpsMoePlanePtr *planes,
                                          device half *mid,
                                          constant OpsMoeParams &p,
                                          device const uint *bucket_meta,
                                          threadgroup uint *s_tg,
                                          threadgroup uint *b_tg,
                                          uint2 tgid, uint tid, uint lane, uint sg) {
    uint b_off = bucket_meta[0] + bucket_meta[1];
    uint nb = bucket_meta[2];
    if (tgid.y >= nb) return;
    OpsMoeBucket bk = buckets[b_off + tgid.y];
    uint n = min(bk.len, 8u);
    if (n == 0u) return;

    uint cols = p.hidden;
    uint cols8 = cols >> 3;
    if (tid < n) {
        uint s = sorted_slots[bk.start + tid];
        s_tg[tid] = s;
        b_tg[tid] = (s / p.top_k) * cols8;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    OpsMoePlanePtr ep = planes[bk.expert_id];
    device const uint4 *x128 = reinterpret_cast<device const uint4 *>(x_raw);
    uint is_up = lane >> 4;
    uint sub_lane = lane & 15u;
    uint row = tgid.x * 4u + sg;
    if (row >= p.inter) return;
    device const uchar *wb_ptr = reinterpret_cast<device const uchar *>(is_up ? ep.up_addr : ep.gate_addr);
    float scale2 = is_up ? ep.up_scale2 : ep.gate_scale2;
    ulong wb = (FMT == 0) ? (ulong(p.inter) * (cols >> 1)) : (ulong(p.inter) * cols);
    uint ss = cols >> 4;
    uint b0 = b_tg[0], b1 = (n > 1u) ? b_tg[1] : b0, b2 = (n > 2u) ? b_tg[2] : b0, b3 = (n > 3u) ? b_tg[3] : b0;
    uint b4 = (n > 4u) ? b_tg[4] : b0, b5 = (n > 5u) ? b_tg[5] : b0, b6 = (n > 6u) ? b_tg[6] : b0, b7 = (n > 7u) ? b_tg[7] : b0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint g = sub_lane; g < ss; g += 16u) {
        half4 w0, w1, w2, w3; float sc;
        ops_moe_load_16w<FMT>(wb_ptr, wb, row, cols, g, w0, w1, w2, w3, sc);
        uint xo2 = g * 2u;
        #define GUS8_STEP(K, BASE) do { \
            uint4 p0 = x128[(BASE) + xo2 + 0u], p1 = x128[(BASE) + xo2 + 1u]; \
            half d = dot(w0, as_type<half4>(p0.xy)) + dot(w1, as_type<half4>(p0.zw)) \
                   + dot(w2, as_type<half4>(p1.xy)) + dot(w3, as_type<half4>(p1.zw)); \
            a##K = fma(float(d), sc, a##K); \
        } while (0)
        GUS8_STEP(0, b0);
        if (n > 1u) { GUS8_STEP(1, b1); }
        if (n > 2u) { GUS8_STEP(2, b2); }
        if (n > 3u) { GUS8_STEP(3, b3); }
        if (n > 4u) { GUS8_STEP(4, b4); }
        if (n > 5u) { GUS8_STEP(5, b5); }
        if (n > 6u) { GUS8_STEP(6, b6); }
        if (n > 7u) { GUS8_STEP(7, b7); }
        #undef GUS8_STEP
    }
    #define GUS8_ST(K) do { \
        float v = ops_half_simd_sum(a##K) * scale2; \
        float peer = simd_shuffle_xor(v, 16u); \
        if (sub_lane == 0u && is_up == 0u) { \
            mid[ulong(s_tg[K]) * p.inter + row] = half(ops_moe_act(v, peer, p.act_mode, p.gate_cap, p.up_cap)); \
        } \
    } while (0)
    GUS8_ST(0);
    if (n > 1u) { GUS8_ST(1); }
    if (n > 2u) { GUS8_ST(2); }
    if (n > 3u) { GUS8_ST(3); }
    if (n > 4u) { GUS8_ST(4); }
    if (n > 5u) { GUS8_ST(5); }
    if (n > 6u) { GUS8_ST(6); }
    if (n > 7u) { GUS8_ST(7); }
    #undef GUS8_ST
}

// Tier-3 split-token & split-gate/up 16-lane 16-token register-resident MoE (len 9..16):
// Splits tokens [0..7] (sg & 1 == 0) and [8..n-1] (sg & 1 == 1) across a co-resident SIMD pair on the
// SAME row (2 rows/TG), so each thread holds ONLY 8 float acc regs + 8 register offsets (0 spill, 0 SRAM reads in K-loop, 100% L1 weight hit)!
template<int FMT>
static inline void ops_moe_gu_reg_s16_impl(device const uchar *x_raw,
                                           device const uint *sorted_slots,
                                           device const OpsMoeBucket *buckets,
                                           device const OpsMoePlanePtr *planes,
                                           device half *mid,
                                           constant OpsMoeParams &p,
                                           device const uint *bucket_meta,
                                           threadgroup uint *s_tg,
                                           threadgroup uint *b_tg,
                                           uint2 tgid, uint tid, uint lane, uint sg) {
    uint b_off = bucket_meta[0] + bucket_meta[1] + bucket_meta[2];
    uint nb = bucket_meta[3];
    if (tgid.y >= nb) return;
    OpsMoeBucket bk = buckets[b_off + tgid.y];
    uint n = min(bk.len, 16u);
    if (n == 0u) return;

    uint cols = p.hidden;
    uint cols8 = cols >> 3;
    if (tid < n) {
        uint s = sorted_slots[bk.start + tid];
        s_tg[tid] = s;
        b_tg[tid] = (s / p.top_k) * cols8;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_pair = sg >> 1;
    uint half_id = sg & 1u;
    uint row = tgid.x * 2u + sg_pair;
    uint k_base = half_id * 8u;
    if (row >= p.inter || k_base >= n) return;
    uint m = min(8u, n - k_base);

    OpsMoePlanePtr ep = planes[bk.expert_id];
    device const uint4 *x128 = reinterpret_cast<device const uint4 *>(x_raw);
    uint is_up = lane >> 4;
    uint sub_lane = lane & 15u;
    device const uchar *wb_ptr = reinterpret_cast<device const uchar *>(is_up ? ep.up_addr : ep.gate_addr);
    float scale2 = is_up ? ep.up_scale2 : ep.gate_scale2;
    ulong wb = (FMT == 0) ? (ulong(p.inter) * (cols >> 1)) : (ulong(p.inter) * cols);
    uint ss = cols >> 4;

    uint b0 = b_tg[k_base + 0u];
    uint b1 = (m > 1u) ? b_tg[k_base + 1u] : b0;
    uint b2 = (m > 2u) ? b_tg[k_base + 2u] : b0;
    uint b3 = (m > 3u) ? b_tg[k_base + 3u] : b0;
    uint b4 = (m > 4u) ? b_tg[k_base + 4u] : b0;
    uint b5 = (m > 5u) ? b_tg[k_base + 5u] : b0;
    uint b6 = (m > 6u) ? b_tg[k_base + 6u] : b0;
    uint b7 = (m > 7u) ? b_tg[k_base + 7u] : b0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint g = sub_lane; g < ss; g += 16u) {
        half4 w0, w1, w2, w3; float sc;
        ops_moe_load_16w<FMT>(wb_ptr, wb, row, cols, g, w0, w1, w2, w3, sc);
        uint xo2 = g * 2u;
        #define GUS16_STEP(K, BASE) do { \
            uint4 p0 = x128[(BASE) + xo2 + 0u], p1 = x128[(BASE) + xo2 + 1u]; \
            half d = dot(w0, as_type<half4>(p0.xy)) + dot(w1, as_type<half4>(p0.zw)) \
                   + dot(w2, as_type<half4>(p1.xy)) + dot(w3, as_type<half4>(p1.zw)); \
            a##K = fma(float(d), sc, a##K); \
        } while (0)
        GUS16_STEP(0, b0);
        if (m > 1u) { GUS16_STEP(1, b1); }
        if (m > 2u) { GUS16_STEP(2, b2); }
        if (m > 3u) { GUS16_STEP(3, b3); }
        if (m > 4u) { GUS16_STEP(4, b4); }
        if (m > 5u) { GUS16_STEP(5, b5); }
        if (m > 6u) { GUS16_STEP(6, b6); }
        if (m > 7u) { GUS16_STEP(7, b7); }
        #undef GUS16_STEP
    }
    #define GUS16_ST(K) do { \
        float v = ops_half_simd_sum(a##K) * scale2; \
        float peer = simd_shuffle_xor(v, 16u); \
        if (sub_lane == 0u && is_up == 0u) { \
            mid[ulong(s_tg[k_base + K]) * p.inter + row] = half(ops_moe_act(v, peer, p.act_mode, p.gate_cap, p.up_cap)); \
        } \
    } while (0)
    GUS16_ST(0);
    if (m > 1u) { GUS16_ST(1); }
    if (m > 2u) { GUS16_ST(2); }
    if (m > 3u) { GUS16_ST(3); }
    if (m > 4u) { GUS16_ST(4); }
    if (m > 5u) { GUS16_ST(5); }
    if (m > 6u) { GUS16_ST(6); }
    if (m > 7u) { GUS16_ST(7); }
    #undef GUS16_ST
}

template<int FMT>
static inline void ops_moe_dn_reg_s2_impl(device const half *mid,
                                          device const uint *sorted_slots,
                                          device const float *top_wts,
                                          device const OpsMoeBucket *buckets,
                                          device const OpsMoePlanePtr *planes,
                                          device float *slot_out_f,
                                          constant OpsMoeParams &p,
                                          device const uint *bucket_meta,
                                          threadgroup uint *s_tg,
                                          threadgroup uint *m_tg,
                                          threadgroup float *sc_tg,
                                          uint2 tgid, uint tid, uint lane, uint sg) {
    uint nb = bucket_meta[0];
    if (tgid.y >= nb) return;
    OpsMoeBucket bk = buckets[tgid.y];
    uint n = min(bk.len, 2u);
    if (n == 0u) return;

    uint cols = p.inter;
    uint cols8 = cols >> 3;
    OpsMoePlanePtr ep = planes[bk.expert_id];
    if (tid < n) {
        uint s = sorted_slots[bk.start + tid];
        s_tg[tid] = s;
        m_tg[tid] = s * cols8;
        sc_tg[tid] = top_wts[s] * ep.down_scale2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint4 *m128 = reinterpret_cast<device const uint4 *>(mid);
    uint sub_sg = lane >> 4;
    uint sub_lane = lane & 15u;
    uint r0 = tgid.x * 16u + sg * 4u + sub_sg * 2u;
    if (r0 >= p.hidden) return;
    uint r1 = r0 + 1u;
    bool v1 = (r1 < p.hidden);
    device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
    ulong wb = (FMT == 0) ? (ulong(p.hidden) * (cols >> 1)) : (ulong(p.hidden) * cols);
    uint ss = cols >> 4;

    if (n == 1u) {
        uint s0 = s_tg[0], m0 = m_tg[0];
        float sc_out = sc_tg[0];
        float a0 = 0.0f, a1 = 0.0f;
        for (uint g = sub_lane; g < ss; g += 16u) {
            uint mo2 = g * 2u;
            uint4 p0 = m128[m0 + mo2 + 0u], p1 = m128[m0 + mo2 + 1u];
            half4 x0 = as_type<half4>(p0.xy), x1 = as_type<half4>(p0.zw);
            half4 x2 = as_type<half4>(p1.xy), x3 = as_type<half4>(p1.zw);
            half4 w0, w1, w2, w3; float sc;
            ops_moe_load_16w<FMT>(db, wb, r0, cols, g, w0, w1, w2, w3, sc);
            a0 = fma(float(half(dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3))), sc, a0);
            if (v1) {
                ops_moe_load_16w<FMT>(db, wb, r1, cols, g, w0, w1, w2, w3, sc);
                a1 = fma(float(half(dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3))), sc, a1);
            }
        }
        float v0 = ops_half_simd_sum(a0) * sc_out;
        float v1o = v1 ? (ops_half_simd_sum(a1) * sc_out) : 0.0f;
        if (sub_lane == 0u) {
            ulong dst = ulong(s0) * p.hidden + r0;
            slot_out_f[dst] = v0;
            if (v1) slot_out_f[dst + 1u] = v1o;
        }
    } else {
        uint s0 = s_tg[0], s1 = s_tg[1], m0 = m_tg[0], m1 = m_tg[1];
        float sc0o = sc_tg[0], sc1o = sc_tg[1];
        float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
        for (uint g = sub_lane; g < ss; g += 16u) {
            uint mo2 = g * 2u;
            uint4 p0 = m128[m0 + mo2 + 0u], p1 = m128[m0 + mo2 + 1u];
            half4 x0 = as_type<half4>(p0.xy), x1 = as_type<half4>(p0.zw);
            half4 x2 = as_type<half4>(p1.xy), x3 = as_type<half4>(p1.zw);
            uint4 q0 = m128[m1 + mo2 + 0u], q1 = m128[m1 + mo2 + 1u];
            half4 y0 = as_type<half4>(q0.xy), y1 = as_type<half4>(q0.zw);
            half4 y2 = as_type<half4>(q1.xy), y3 = as_type<half4>(q1.zw);
            half4 w0, w1, w2, w3; float sc;
            ops_moe_load_16w<FMT>(db, wb, r0, cols, g, w0, w1, w2, w3, sc);
            a00 = fma(float(half(dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3))), sc, a00);
            a01 = fma(float(half(dot(w0, y0) + dot(w1, y1) + dot(w2, y2) + dot(w3, y3))), sc, a01);
            if (v1) {
                ops_moe_load_16w<FMT>(db, wb, r1, cols, g, w0, w1, w2, w3, sc);
                a10 = fma(float(half(dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3))), sc, a10);
                a11 = fma(float(half(dot(w0, y0) + dot(w1, y1) + dot(w2, y2) + dot(w3, y3))), sc, a11);
            }
        }
        float v00 = ops_half_simd_sum(a00) * sc0o, v01 = ops_half_simd_sum(a01) * sc1o;
        float v10 = v1 ? (ops_half_simd_sum(a10) * sc0o) : 0.0f;
        float v11 = v1 ? (ops_half_simd_sum(a11) * sc1o) : 0.0f;
        if (sub_lane == 0u) {
            ulong d0 = ulong(s0) * p.hidden + r0;
            ulong d1 = ulong(s1) * p.hidden + r0;
            slot_out_f[d0] = v00; slot_out_f[d1] = v01;
            if (v1) { slot_out_f[d0 + 1u] = v10; slot_out_f[d1 + 1u] = v11; }
        }
    }
}

template<int FMT>
static inline void ops_moe_dn_reg_s4_impl(device const half *mid,
                                          device const uint *sorted_slots,
                                          device const float *top_wts,
                                          device const OpsMoeBucket *buckets,
                                          device const OpsMoePlanePtr *planes,
                                          device float *slot_out_f,
                                          constant OpsMoeParams &p,
                                          device const uint *bucket_meta,
                                          threadgroup uint *s_tg,
                                          threadgroup uint *m_tg,
                                          threadgroup float *sc_tg,
                                          uint2 tgid, uint tid, uint lane, uint sg) {
    uint b_off = bucket_meta[0];
    uint nb = bucket_meta[1];
    if (tgid.y >= nb) return;
    OpsMoeBucket bk = buckets[b_off + tgid.y];
    uint n = min(bk.len, 4u);
    if (n == 0u) return;

    uint cols = p.inter;
    uint cols8 = cols >> 3;
    OpsMoePlanePtr ep = planes[bk.expert_id];
    if (tid < n) {
        uint s = sorted_slots[bk.start + tid];
        s_tg[tid] = s;
        m_tg[tid] = s * cols8;
        sc_tg[tid] = top_wts[s] * ep.down_scale2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint4 *m128 = reinterpret_cast<device const uint4 *>(mid);
    uint sub_sg = lane >> 4;
    uint sub_lane = lane & 15u;
    uint row = tgid.x * 8u + sg * 2u + sub_sg;
    if (row >= p.hidden) return;
    device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
    ulong wb = (FMT == 0) ? (ulong(p.hidden) * (cols >> 1)) : (ulong(p.hidden) * cols);
    uint ss = cols >> 4;
    uint m0 = m_tg[0], m1 = (n > 1u) ? m_tg[1] : m0, m2 = (n > 2u) ? m_tg[2] : m0, m3 = (n > 3u) ? m_tg[3] : m0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint g = sub_lane; g < ss; g += 16u) {
        half4 w0, w1, w2, w3; float sc;
        ops_moe_load_16w<FMT>(db, wb, row, cols, g, w0, w1, w2, w3, sc);
        uint mo2 = g * 2u;
        #define DNS4_STEP(K, BASE) do { \
            uint4 p0 = m128[(BASE) + mo2 + 0u], p1 = m128[(BASE) + mo2 + 1u]; \
            half d = dot(w0, as_type<half4>(p0.xy)) + dot(w1, as_type<half4>(p0.zw)) \
                   + dot(w2, as_type<half4>(p1.xy)) + dot(w3, as_type<half4>(p1.zw)); \
            a##K = fma(float(d), sc, a##K); \
        } while (0)
        DNS4_STEP(0, m0);
        if (n > 1u) { DNS4_STEP(1, m1); }
        if (n > 2u) { DNS4_STEP(2, m2); }
        if (n > 3u) { DNS4_STEP(3, m3); }
        #undef DNS4_STEP
    }
    #define DNS4_ST(K) do { \
        float v = ops_half_simd_sum(a##K) * sc_tg[K]; \
        if (sub_lane == 0u) slot_out_f[ulong(s_tg[K]) * p.hidden + row] = v; \
    } while (0)
    DNS4_ST(0);
    if (n > 1u) { DNS4_ST(1); }
    if (n > 2u) { DNS4_ST(2); }
    if (n > 3u) { DNS4_ST(3); }
    #undef DNS4_ST
}

template<int FMT>
static inline void ops_moe_dn_reg_s8_impl(device const half *mid,
                                          device const uint *sorted_slots,
                                          device const float *top_wts,
                                          device const OpsMoeBucket *buckets,
                                          device const OpsMoePlanePtr *planes,
                                          device float *slot_out_f,
                                          constant OpsMoeParams &p,
                                          device const uint *bucket_meta,
                                          threadgroup uint *s_tg,
                                          threadgroup uint *m_tg,
                                          threadgroup float *sc_tg,
                                          uint2 tgid, uint tid, uint lane, uint sg) {
    uint b_off = bucket_meta[0] + bucket_meta[1];
    uint nb = bucket_meta[2];
    if (tgid.y >= nb) return;
    OpsMoeBucket bk = buckets[b_off + tgid.y];
    uint n = min(bk.len, 8u);
    if (n == 0u) return;

    uint cols = p.inter;
    uint cols8 = cols >> 3;
    OpsMoePlanePtr ep = planes[bk.expert_id];
    if (tid < n) {
        uint s = sorted_slots[bk.start + tid];
        s_tg[tid] = s;
        m_tg[tid] = s * cols8;
        sc_tg[tid] = top_wts[s] * ep.down_scale2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint4 *m128 = reinterpret_cast<device const uint4 *>(mid);
    uint sub_sg = lane >> 4;
    uint sub_lane = lane & 15u;
    uint row = tgid.x * 8u + sg * 2u + sub_sg;
    if (row >= p.hidden) return;
    device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
    ulong wb = (FMT == 0) ? (ulong(p.hidden) * (cols >> 1)) : (ulong(p.hidden) * cols);
    uint ss = cols >> 4;
    uint m0 = m_tg[0], m1 = (n > 1u) ? m_tg[1] : m0, m2 = (n > 2u) ? m_tg[2] : m0, m3 = (n > 3u) ? m_tg[3] : m0;
    uint m4 = (n > 4u) ? m_tg[4] : m0, m5 = (n > 5u) ? m_tg[5] : m0, m6 = (n > 6u) ? m_tg[6] : m0, m7 = (n > 7u) ? m_tg[7] : m0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint g = sub_lane; g < ss; g += 16u) {
        half4 w0, w1, w2, w3; float sc;
        ops_moe_load_16w<FMT>(db, wb, row, cols, g, w0, w1, w2, w3, sc);
        uint mo2 = g * 2u;
        #define DNS8_STEP(K, BASE) do { \
            uint4 p0 = m128[(BASE) + mo2 + 0u], p1 = m128[(BASE) + mo2 + 1u]; \
            half d = dot(w0, as_type<half4>(p0.xy)) + dot(w1, as_type<half4>(p0.zw)) \
                   + dot(w2, as_type<half4>(p1.xy)) + dot(w3, as_type<half4>(p1.zw)); \
            a##K = fma(float(d), sc, a##K); \
        } while (0)
        DNS8_STEP(0, m0);
        if (n > 1u) { DNS8_STEP(1, m1); }
        if (n > 2u) { DNS8_STEP(2, m2); }
        if (n > 3u) { DNS8_STEP(3, m3); }
        if (n > 4u) { DNS8_STEP(4, m4); }
        if (n > 5u) { DNS8_STEP(5, m5); }
        if (n > 6u) { DNS8_STEP(6, m6); }
        if (n > 7u) { DNS8_STEP(7, m7); }
        #undef DNS8_STEP
    }
    #define DNS8_ST(K) do { \
        float v = ops_half_simd_sum(a##K) * sc_tg[K]; \
        if (sub_lane == 0u) slot_out_f[ulong(s_tg[K]) * p.hidden + row] = v; \
    } while (0)
    DNS8_ST(0);
    if (n > 1u) { DNS8_ST(1); }
    if (n > 2u) { DNS8_ST(2); }
    if (n > 3u) { DNS8_ST(3); }
    if (n > 4u) { DNS8_ST(4); }
    if (n > 5u) { DNS8_ST(5); }
    if (n > 6u) { DNS8_ST(6); }
    if (n > 7u) { DNS8_ST(7); }
    #undef DNS8_ST
}

// Tier-3 split-token 16-lane 16-token register-resident MoE down_proj (len 9..16):
// Both half-SIMDs of the SAME SIMD share row `tgid.x * 4 + sg` (100% L1 weight hit!):
// lanes 0..15 handle tokens 0..7, lanes 16..31 handle tokens 8..n-1 -> ONLY 8 float acc regs (0 spill)!
template<int FMT>
static inline void ops_moe_dn_reg_s16_impl(device const half *mid,
                                           device const uint *sorted_slots,
                                           device const float *top_wts,
                                           device const OpsMoeBucket *buckets,
                                           device const OpsMoePlanePtr *planes,
                                           device float *slot_out_f,
                                           constant OpsMoeParams &p,
                                           device const uint *bucket_meta,
                                           threadgroup uint *s_tg,
                                           threadgroup uint *m_tg,
                                           threadgroup float *sc_tg,
                                           uint2 tgid, uint tid, uint lane, uint sg) {
    uint b_off = bucket_meta[0] + bucket_meta[1] + bucket_meta[2];
    uint nb = bucket_meta[3];
    if (tgid.y >= nb) return;
    OpsMoeBucket bk = buckets[b_off + tgid.y];
    uint n = min(bk.len, 16u);
    if (n == 0u) return;

    uint cols = p.inter;
    uint cols8 = cols >> 3;
    OpsMoePlanePtr ep = planes[bk.expert_id];
    if (tid < n) {
        uint s = sorted_slots[bk.start + tid];
        s_tg[tid] = s;
        m_tg[tid] = s * cols8;
        sc_tg[tid] = top_wts[s] * ep.down_scale2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_id = lane >> 4;
    uint sub_lane = lane & 15u;
    uint row = tgid.x * 4u + sg;
    uint k_base = half_id * 8u;
    if (row >= p.hidden || k_base >= n) return;
    uint m = min(8u, n - k_base);

    device const uint4 *m128 = reinterpret_cast<device const uint4 *>(mid);
    device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
    ulong wb = (FMT == 0) ? (ulong(p.hidden) * (cols >> 1)) : (ulong(p.hidden) * cols);
    uint ss = cols >> 4;

    uint m0 = m_tg[k_base + 0u];
    uint m1 = (m > 1u) ? m_tg[k_base + 1u] : m0;
    uint m2 = (m > 2u) ? m_tg[k_base + 2u] : m0;
    uint m3 = (m > 3u) ? m_tg[k_base + 3u] : m0;
    uint m4 = (m > 4u) ? m_tg[k_base + 4u] : m0;
    uint m5 = (m > 5u) ? m_tg[k_base + 5u] : m0;
    uint m6 = (m > 6u) ? m_tg[k_base + 6u] : m0;
    uint m7 = (m > 7u) ? m_tg[k_base + 7u] : m0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint g = sub_lane; g < ss; g += 16u) {
        half4 w0, w1, w2, w3; float sc;
        ops_moe_load_16w<FMT>(db, wb, row, cols, g, w0, w1, w2, w3, sc);
        uint mo2 = g * 2u;
        #define DNS16_STEP(K, BASE) do { \
            uint4 p0 = m128[(BASE) + mo2 + 0u], p1 = m128[(BASE) + mo2 + 1u]; \
            half d = dot(w0, as_type<half4>(p0.xy)) + dot(w1, as_type<half4>(p0.zw)) \
                   + dot(w2, as_type<half4>(p1.xy)) + dot(w3, as_type<half4>(p1.zw)); \
            a##K = fma(float(d), sc, a##K); \
        } while (0)
        DNS16_STEP(0, m0);
        if (m > 1u) { DNS16_STEP(1, m1); }
        if (m > 2u) { DNS16_STEP(2, m2); }
        if (m > 3u) { DNS16_STEP(3, m3); }
        if (m > 4u) { DNS16_STEP(4, m4); }
        if (m > 5u) { DNS16_STEP(5, m5); }
        if (m > 6u) { DNS16_STEP(6, m6); }
        if (m > 7u) { DNS16_STEP(7, m7); }
        #undef DNS16_STEP
    }
    #define DNS16_ST(K) do { \
        float v = ops_half_simd_sum(a##K) * sc_tg[k_base + K]; \
        if (sub_lane == 0u) slot_out_f[ulong(s_tg[k_base + K]) * p.hidden + row] = v; \
    } while (0)
    DNS16_ST(0);
    if (m > 1u) { DNS16_ST(1); }
    if (m > 2u) { DNS16_ST(2); }
    if (m > 3u) { DNS16_ST(3); }
    if (m > 4u) { DNS16_ST(4); }
    if (m > 5u) { DNS16_ST(5); }
    if (m > 6u) { DNS16_ST(6); }
    if (m > 7u) { DNS16_ST(7); }
    #undef DNS16_ST
}

#define DEFINE_OPS_MOE_REG_PAIR(SFX, FMT) \
kernel void ops_moe_gu_##SFX##_s2(device const uchar *x_raw [[buffer(0)]], \
                                  device const uint *sorted_slots [[buffer(1)]], \
                                  device const OpsMoeBucket *buckets [[buffer(2)]], \
                                  device const OpsMoePlanePtr *planes [[buffer(3)]], \
                                  device half *mid [[buffer(4)]], \
                                  constant OpsMoeParams &p [[buffer(5)]], \
                                  device const uint *bucket_meta [[buffer(6)]], \
                                  uint2 tgid [[threadgroup_position_in_grid]], \
                                  uint tid [[thread_index_in_threadgroup]], \
                                  uint lane [[thread_index_in_simdgroup]], \
                                  uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup uint s_tg[2]; \
    threadgroup uint b_tg[2]; \
    ops_moe_gu_reg_s2_impl<FMT>(x_raw, sorted_slots, buckets, planes, mid, p, bucket_meta, s_tg, b_tg, tgid, tid, lane, sg); \
} \
kernel void ops_moe_gu_##SFX##_s4(device const uchar *x_raw [[buffer(0)]], \
                                  device const uint *sorted_slots [[buffer(1)]], \
                                  device const OpsMoeBucket *buckets [[buffer(2)]], \
                                  device const OpsMoePlanePtr *planes [[buffer(3)]], \
                                  device half *mid [[buffer(4)]], \
                                  constant OpsMoeParams &p [[buffer(5)]], \
                                  device const uint *bucket_meta [[buffer(6)]], \
                                  uint2 tgid [[threadgroup_position_in_grid]], \
                                  uint tid [[thread_index_in_threadgroup]], \
                                  uint lane [[thread_index_in_simdgroup]], \
                                  uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup uint s_tg[4]; \
    threadgroup uint b_tg[4]; \
    ops_moe_gu_reg_s4_impl<FMT>(x_raw, sorted_slots, buckets, planes, mid, p, bucket_meta, s_tg, b_tg, tgid, tid, lane, sg); \
} \
kernel void ops_moe_gu_##SFX##_s8(device const uchar *x_raw [[buffer(0)]], \
                                  device const uint *sorted_slots [[buffer(1)]], \
                                  device const OpsMoeBucket *buckets [[buffer(2)]], \
                                  device const OpsMoePlanePtr *planes [[buffer(3)]], \
                                  device half *mid [[buffer(4)]], \
                                  constant OpsMoeParams &p [[buffer(5)]], \
                                  device const uint *bucket_meta [[buffer(6)]], \
                                  uint2 tgid [[threadgroup_position_in_grid]], \
                                  uint tid [[thread_index_in_threadgroup]], \
                                  uint lane [[thread_index_in_simdgroup]], \
                                  uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup uint s_tg[8]; \
    threadgroup uint b_tg[8]; \
    ops_moe_gu_reg_s8_impl<FMT>(x_raw, sorted_slots, buckets, planes, mid, p, bucket_meta, s_tg, b_tg, tgid, tid, lane, sg); \
} \
kernel void ops_moe_gu_##SFX##_s16(device const uchar *x_raw [[buffer(0)]], \
                                   device const uint *sorted_slots [[buffer(1)]], \
                                   device const OpsMoeBucket *buckets [[buffer(2)]], \
                                   device const OpsMoePlanePtr *planes [[buffer(3)]], \
                                   device half *mid [[buffer(4)]], \
                                   constant OpsMoeParams &p [[buffer(5)]], \
                                   device const uint *bucket_meta [[buffer(6)]], \
                                   uint2 tgid [[threadgroup_position_in_grid]], \
                                   uint tid [[thread_index_in_threadgroup]], \
                                   uint lane [[thread_index_in_simdgroup]], \
                                   uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup uint s_tg[16]; \
    threadgroup uint b_tg[16]; \
    ops_moe_gu_reg_s16_impl<FMT>(x_raw, sorted_slots, buckets, planes, mid, p, bucket_meta, s_tg, b_tg, tgid, tid, lane, sg); \
} \
kernel void ops_moe_dn_##SFX##_s2(device const half *mid [[buffer(0)]], \
                                  device const uint *sorted_slots [[buffer(1)]], \
                                  device const float *top_wts [[buffer(2)]], \
                                  device const OpsMoeBucket *buckets [[buffer(3)]], \
                                  device const OpsMoePlanePtr *planes [[buffer(4)]], \
                                  device float *slot_out_f [[buffer(5)]], \
                                  constant OpsMoeParams &p [[buffer(6)]], \
                                  device const uint *bucket_meta [[buffer(7)]], \
                                  uint2 tgid [[threadgroup_position_in_grid]], \
                                  uint tid [[thread_index_in_threadgroup]], \
                                  uint lane [[thread_index_in_simdgroup]], \
                                  uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup uint s_tg[2]; \
    threadgroup uint m_tg[2]; \
    threadgroup float sc_tg[2]; \
    ops_moe_dn_reg_s2_impl<FMT>(mid, sorted_slots, top_wts, buckets, planes, slot_out_f, p, bucket_meta, s_tg, m_tg, sc_tg, tgid, tid, lane, sg); \
} \
kernel void ops_moe_dn_##SFX##_s4(device const half *mid [[buffer(0)]], \
                                  device const uint *sorted_slots [[buffer(1)]], \
                                  device const float *top_wts [[buffer(2)]], \
                                  device const OpsMoeBucket *buckets [[buffer(3)]], \
                                  device const OpsMoePlanePtr *planes [[buffer(4)]], \
                                  device float *slot_out_f [[buffer(5)]], \
                                  constant OpsMoeParams &p [[buffer(6)]], \
                                  device const uint *bucket_meta [[buffer(7)]], \
                                  uint2 tgid [[threadgroup_position_in_grid]], \
                                  uint tid [[thread_index_in_threadgroup]], \
                                  uint lane [[thread_index_in_simdgroup]], \
                                  uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup uint s_tg[4]; \
    threadgroup uint m_tg[4]; \
    threadgroup float sc_tg[4]; \
    ops_moe_dn_reg_s4_impl<FMT>(mid, sorted_slots, top_wts, buckets, planes, slot_out_f, p, bucket_meta, s_tg, m_tg, sc_tg, tgid, tid, lane, sg); \
} \
kernel void ops_moe_dn_##SFX##_s8(device const half *mid [[buffer(0)]], \
                                  device const uint *sorted_slots [[buffer(1)]], \
                                  device const float *top_wts [[buffer(2)]], \
                                  device const OpsMoeBucket *buckets [[buffer(3)]], \
                                  device const OpsMoePlanePtr *planes [[buffer(4)]], \
                                  device float *slot_out_f [[buffer(5)]], \
                                  constant OpsMoeParams &p [[buffer(6)]], \
                                  device const uint *bucket_meta [[buffer(7)]], \
                                  uint2 tgid [[threadgroup_position_in_grid]], \
                                  uint tid [[thread_index_in_threadgroup]], \
                                  uint lane [[thread_index_in_simdgroup]], \
                                  uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup uint s_tg[8]; \
    threadgroup uint m_tg[8]; \
    threadgroup float sc_tg[8]; \
    ops_moe_dn_reg_s8_impl<FMT>(mid, sorted_slots, top_wts, buckets, planes, slot_out_f, p, bucket_meta, s_tg, m_tg, sc_tg, tgid, tid, lane, sg); \
} \
kernel void ops_moe_dn_##SFX##_s16(device const half *mid [[buffer(0)]], \
                                   device const uint *sorted_slots [[buffer(1)]], \
                                   device const float *top_wts [[buffer(2)]], \
                                   device const OpsMoeBucket *buckets [[buffer(3)]], \
                                   device const OpsMoePlanePtr *planes [[buffer(4)]], \
                                   device float *slot_out_f [[buffer(5)]], \
                                   constant OpsMoeParams &p [[buffer(6)]], \
                                   device const uint *bucket_meta [[buffer(7)]], \
                                   uint2 tgid [[threadgroup_position_in_grid]], \
                                   uint tid [[thread_index_in_threadgroup]], \
                                   uint lane [[thread_index_in_simdgroup]], \
                                   uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup uint s_tg[16]; \
    threadgroup uint m_tg[16]; \
    threadgroup float sc_tg[16]; \
    ops_moe_dn_reg_s16_impl<FMT>(mid, sorted_slots, top_wts, buckets, planes, slot_out_f, p, bucket_meta, s_tg, m_tg, sc_tg, tgid, tid, lane, sg); \
}

DEFINE_OPS_MOE_REG_PAIR(nvfp4, 0)
DEFINE_OPS_MOE_REG_PAIR(mxfp8, 1)
#undef DEFINE_OPS_MOE_REG_PAIR

// Fused FP32 slot_out butterfly combine + static k=4 mlp_sconv + optional conv_hist + optional resid add
// + optional speculative tree mode (tm.tree_mode != 0, saves hist without mutating conv_state)!
kernel void ops_moe_slot_reduce_conv(device const float *slot_out_f [[buffer(0)]],
                                     device float *out [[buffer(1)]],
                                     constant OpsMoeParams &p [[buffer(2)]],
                                     device const float *conv_w [[buffer(3)]],
                                     device float *conv_state [[buffer(4)]],
                                     device const float *resid [[buffer(5)]],
                                     device float *conv_hist [[buffer(6)]],
                                     constant OpsTreeMeta &tm [[buffer(7)]],
                                     uint c [[thread_position_in_grid]]) {
    if (c >= p.hidden) return;
    uint h = p.hidden;
    float w0 = conv_w[ulong(c) * 4u + 0u];
    float w1 = conv_w[ulong(c) * 4u + 1u];
    float w2 = conv_w[ulong(c) * 4u + 2u];
    float w3 = conv_w[ulong(c) * 4u + 3u];
    float s0 = conv_state[0u * h + c];
    float s1 = conv_state[1u * h + c];
    float s2 = conv_state[2u * h + c];
    bool save_h = (p.fuse_flags & 256u) != 0u;
    bool has_res = (p.fuse_flags & 4u) != 0u;
    if (save_h) {
        conv_hist[0u * h + c] = s0;
        conv_hist[1u * h + c] = s1;
        conv_hist[2u * h + c] = s2;
    }
    if (tm.tree_mode != 0u && p.count <= 16u) {
        float vals[16];
        for (uint t = 0u; t < p.count; ++t) {
            ulong sbase = ulong(t) * p.top_k;
            float v;
            if (p.top_k == 8u) {
                float v0 = slot_out_f[(sbase + 0u) * h + c] + slot_out_f[(sbase + 4u) * h + c];
                float v1 = slot_out_f[(sbase + 1u) * h + c] + slot_out_f[(sbase + 5u) * h + c];
                float v2 = slot_out_f[(sbase + 2u) * h + c] + slot_out_f[(sbase + 6u) * h + c];
                float v3 = slot_out_f[(sbase + 3u) * h + c] + slot_out_f[(sbase + 7u) * h + c];
                v = (v0 + v2) + (v1 + v3);
            } else {
                v = 0.0f;
                for (uint k = 0u; k < p.top_k; ++k) v += slot_out_f[(sbase + k) * h + c];
            }
            vals[t] = v;
            if (save_h) conv_hist[ulong(3u + t) * h + c] = v;
            int p1 = int(tm.parents[t]);
            int p2 = (p1 >= 0) ? int(tm.parents[p1]) : -1;
            int p3 = (p2 >= 0) ? int(tm.parents[p2]) : -1;
            float t1 = (p1 >= 0) ? vals[p1] : s2;
            float t2 = (p2 >= 0) ? vals[p2] : ((p1 >= 0) ? s2 : s1);
            float t3 = (p3 >= 0) ? vals[p3] : ((p2 >= 0) ? s2 : ((p1 >= 0) ? s1 : s0));
            float y = (w0 * t3 + w1 * t2 + w2 * t1 + w3 * v + v) * p.conv_inv_scale;
            if (has_res) y += resid[ulong(t) * h + c];
            out[ulong(t) * h + c] = y;
        }
        return;
    }
    for (uint t = 0u; t < p.count; ++t) {
        ulong sbase = ulong(t) * p.top_k;
        float v;
        if (p.top_k == 8u) {
            float v0 = slot_out_f[(sbase + 0u) * h + c] + slot_out_f[(sbase + 4u) * h + c];
            float v1 = slot_out_f[(sbase + 1u) * h + c] + slot_out_f[(sbase + 5u) * h + c];
            float v2 = slot_out_f[(sbase + 2u) * h + c] + slot_out_f[(sbase + 6u) * h + c];
            float v3 = slot_out_f[(sbase + 3u) * h + c] + slot_out_f[(sbase + 7u) * h + c];
            v = (v0 + v2) + (v1 + v3);
        } else {
            v = 0.0f;
            for (uint k = 0u; k < p.top_k; ++k) v += slot_out_f[(sbase + k) * h + c];
        }
        if (save_h) conv_hist[ulong(3u + t) * h + c] = v;
        float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * v + v) * p.conv_inv_scale;
        if (has_res) y += resid[ulong(t) * h + c];
        out[ulong(t) * h + c] = y;
        s0 = s1;
        s1 = s2;
        s2 = v;
    }
    conv_state[0u * h + c] = s0;
    conv_state[1u * h + c] = s1;
    conv_state[2u * h + c] = s2;
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// ============================================================================
// Metal 4.1 Hardware NAX Dense BF16 GEMM (BM=64 BN=64 BK=32, 8 KB SRAM = 3 TG/core!)
// Shared across all ops-based architectures (routers, controllers, dense heads/projections).
// ============================================================================
kernel void ops_dense_bf16_gemm_nax(device const float *x [[buffer(0)]],
                                    device const ushort *w [[buffer(1)]],
                                    device float *y [[buffer(2)]],
                                    constant OpsDenseParams &p [[buffer(3)]],
                                    uint2 tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    uint n0 = tgid.x * 64u;
    uint t0 = tgid.y * 64u;
    if (n0 >= p.rows || t0 >= p.count) return;
    threadgroup union {
        struct { half a[64 * 32]; half w[64 * 32]; } st;
        half out[64 * 64]; // 8 KB total = 3 TGs/core!
    } sm;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>(sm.st.a, extents<int, 32, 64>());
    auto tW = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>(sm.st.w, extents<int, 32, 64>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0h;

    uint row_loc = tid >> 1; // 0..63
    uint chunk   = tid & 1u; // 0..1 (16 elems each)
    uint cols4 = p.cols >> 2;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    device const ushort4 *w4 = reinterpret_cast<device const ushort4 *>(w);
    bool a_valid = (t0 + row_loc) < p.count;
    bool w_valid = (n0 + row_loc) < p.rows;
    ulong a_base = a_valid ? (ulong(t0 + row_loc) * cols4) : 0ul;
    ulong w_base = w_valid ? (ulong(n0 + row_loc) * cols4) : 0ul;
    threadgroup half4 *ad = reinterpret_cast<threadgroup half4 *>(sm.st.a + row_loc * 32u + chunk * 16u);
    threadgroup half4 *wd = reinterpret_cast<threadgroup half4 *>(sm.st.w + row_loc * 32u + chunk * 16u);

    for (uint k0 = 0u; k0 < p.cols; k0 += 32u) {
        uint k4 = (k0 >> 2) + chunk * 4u;
        if (a_valid) {
            ad[0] = half4(x4[a_base + k4 + 0u]);
            ad[1] = half4(x4[a_base + k4 + 1u]);
            ad[2] = half4(x4[a_base + k4 + 2u]);
            ad[3] = half4(x4[a_base + k4 + 3u]);
        } else {
            ad[0] = half4(0.0h); ad[1] = half4(0.0h); ad[2] = half4(0.0h); ad[3] = half4(0.0h);
        }
        if (w_valid) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                ushort4 bw = w4[w_base + k4 + j];
                wd[j] = half4(unpack_bf16_1(bw.x), unpack_bf16_1(bw.y),
                              unpack_bf16_1(bw.z), unpack_bf16_1(bw.w));
            }
        } else {
            wd[0] = half4(0.0h); wd[1] = half4(0.0h); wd[2] = half4(0.0h); wd[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tOut = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(sm.out, extents<int, 64, 64>());
    acc.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint m_rem = min(64u, p.count - t0);
    uint n_rem = min(64u, p.rows - n0);
    if ((p.rows & 3u) == 0u && n_rem == 64u) {
        uint rows4 = p.rows >> 2;
        uint n0_4 = n0 >> 2;
        threadgroup const half4 *o4 = reinterpret_cast<threadgroup const half4 *>(sm.out);
        device float4 *y4 = reinterpret_cast<device float4 *>(y);
        for (uint idx = tid; idx < m_rem * 16u; idx += 128u) {
            uint m = idx >> 4;
            uint c4 = idx & 15u;
            y4[ulong(t0 + m) * rows4 + n0_4 + c4] = float4(o4[idx]);
        }
    } else {
        for (uint idx = tid; idx < m_rem * n_rem; idx += 128u) {
            uint m = idx / n_rem;
            uint c = idx % n_rem;
            y[ulong(t0 + m) * p.rows + n0 + c] = float(sm.out[m * 64u + c]);
        }
    }
}

// Fused Prefill NAX MessageController forget+gain BF16 proj + tanh gate blend (BM=64 BN=64 BK=32, 16 KB = 2 TGs/core):
// Computes forget = hid @ W_f^T and gain = hid @ W_g^T in registers and writes out = (1 - tanh(f))*x + tanh(g)*msg
// directly, eliminating 7.2 GB/chunk of intermediate forget/gain DRAM traffic + 192 dispatches!
kernel void ops_message_gate_proj_apply_nax(device const float *x [[buffer(0)]],
                                            device const float *msg [[buffer(1)]],
                                            device const float *hid [[buffer(2)]],
                                            device const ushort *forget_w [[buffer(3)]],
                                            device const ushort *gain_w [[buffer(4)]],
                                            device float *out [[buffer(5)]],
                                            constant OpsDenseParams &p [[buffer(6)]],
                                            uint2 tgid [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]]) {
    uint n0 = tgid.x * 64u;
    uint t0 = tgid.y * 64u;
    if (n0 >= p.rows || t0 >= p.count) return;
    threadgroup union {
        struct { half a[64 * 32]; half wf[64 * 32]; half wg[64 * 32]; } st; // 12 KB
        struct { half f[64 * 64]; half g[64 * 64]; } ep;                     // 16 KB (2 TGs/core!)
    } sm;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA  = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>(sm.st.a,  extents<int, 32, 64>());
    auto tWf = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>(sm.st.wf, extents<int, 32, 64>());
    auto tWg = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>(sm.st.wg, extents<int, 32, 64>());
    auto acc_f = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tWf), half>();
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tWg), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_f.get_capacity(); ++i) {
        if (acc_f.is_valid_element(i)) { acc_f[i] = 0.0h; acc_g[i] = 0.0h; }
    }

    uint row_loc = tid >> 1; // 0..63
    uint chunk   = tid & 1u; // 0..1 (16 elems each)
    uint cols4 = p.cols >> 2;
    device const float4 *h4 = reinterpret_cast<device const float4 *>(hid);
    device const ushort4 *fw4 = reinterpret_cast<device const ushort4 *>(forget_w);
    device const ushort4 *gw4 = reinterpret_cast<device const ushort4 *>(gain_w);
    bool a_valid = (t0 + row_loc) < p.count;
    bool w_valid = (n0 + row_loc) < p.rows;
    ulong a_base = a_valid ? (ulong(t0 + row_loc) * cols4) : 0ul;
    ulong w_base = w_valid ? (ulong(n0 + row_loc) * cols4) : 0ul;
    threadgroup half4 *ad  = reinterpret_cast<threadgroup half4 *>(sm.st.a  + row_loc * 32u + chunk * 16u);
    threadgroup half4 *wfd = reinterpret_cast<threadgroup half4 *>(sm.st.wf + row_loc * 32u + chunk * 16u);
    threadgroup half4 *wgd = reinterpret_cast<threadgroup half4 *>(sm.st.wg + row_loc * 32u + chunk * 16u);

    for (uint k0 = 0u; k0 < p.cols; k0 += 32u) {
        uint k4 = (k0 >> 2) + chunk * 4u;
        if (a_valid) {
            ad[0] = half4(h4[a_base + k4 + 0u]);
            ad[1] = half4(h4[a_base + k4 + 1u]);
            ad[2] = half4(h4[a_base + k4 + 2u]);
            ad[3] = half4(h4[a_base + k4 + 3u]);
        } else {
            ad[0] = half4(0.0h); ad[1] = half4(0.0h); ad[2] = half4(0.0h); ad[3] = half4(0.0h);
        }
        if (w_valid) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                ushort4 fb = fw4[w_base + k4 + j];
                ushort4 gb = gw4[w_base + k4 + j];
                wfd[j] = half4(unpack_bf16_1(fb.x), unpack_bf16_1(fb.y), unpack_bf16_1(fb.z), unpack_bf16_1(fb.w));
                wgd[j] = half4(unpack_bf16_1(gb.x), unpack_bf16_1(gb.y), unpack_bf16_1(gb.z), unpack_bf16_1(gb.w));
            }
        } else {
            wfd[0] = half4(0.0h); wfd[1] = half4(0.0h); wfd[2] = half4(0.0h); wfd[3] = half4(0.0h);
            wgd[0] = half4(0.0h); wgd[1] = half4(0.0h); wgd[2] = half4(0.0h); wgd[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tWf, acc_f);
        op.run(tA, tWg, acc_g);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tEf = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(sm.ep.f, extents<int, 64, 64>());
    auto tEg = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(sm.ep.g, extents<int, 64, 64>());
    acc_f.store(tEf);
    acc_g.store(tEg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint m_rem = min(64u, p.count - t0);
    uint n_rem = min(64u, p.rows - n0);
    if ((p.rows & 3u) == 0u && n_rem == 64u) {
        uint rows4 = p.rows >> 2;
        uint n0_4 = n0 >> 2;
        threadgroup const half4 *f4 = reinterpret_cast<threadgroup const half4 *>(sm.ep.f);
        threadgroup const half4 *g4 = reinterpret_cast<threadgroup const half4 *>(sm.ep.g);
        device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
        device const float4 *m4 = reinterpret_cast<device const float4 *>(msg);
        device float4 *o4 = reinterpret_cast<device float4 *>(out);
        for (uint idx = tid; idx < m_rem * 16u; idx += 128u) {
            uint m = idx >> 4;
            uint c4 = idx & 15u;
            ulong off4 = ulong(t0 + m) * rows4 + n0_4 + c4;
            float4 fv = float4(f4[idx]);
            float4 gv = float4(g4[idx]);
            float4 tf = float4(ops_tanh(fv.x), ops_tanh(fv.y), ops_tanh(fv.z), ops_tanh(fv.w));
            float4 tg = float4(ops_tanh(gv.x), ops_tanh(gv.y), ops_tanh(gv.z), ops_tanh(gv.w));
            o4[off4] = (float4(1.0f) - tf) * x4[off4] + tg * m4[off4];
        }
    } else {
        for (uint idx = tid; idx < m_rem * n_rem; idx += 128u) {
            uint m = idx / n_rem;
            uint c = idx % n_rem;
            ulong off = ulong(t0 + m) * p.rows + n0 + c;
            float fv = float(sm.ep.f[m * 64u + c]);
            float gv = float(sm.ep.g[m * 64u + c]);
            out[off] = (1.0f - ops_tanh(fv)) * x[off] + ops_tanh(gv) * msg[off];
        }
    }
}

// Gather input activations `x[count, hidden]` into contiguous sorted-bucket `half` layout
// `x_sorted[n_slots, hidden]` once before NAX grouped MoE (eliminates 18x random gathers + FP32->FP16 casts!).
kernel void ops_moe_gather_x(device const float *x [[buffer(0)]],
                             device const uint *sorted_slots [[buffer(1)]],
                             device half *x_sorted [[buffer(2)]],
                             constant OpsMoeParams &p [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
    uint d4 = gid.x;
    uint pos = gid.y;
    uint cols4 = p.hidden >> 2;
    uint n_slots = p.count * p.top_k;
    if (d4 >= cols4 || pos >= n_slots) return;
    uint tok = sorted_slots[pos] / p.top_k;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    device half4 *xs4 = reinterpret_cast<device half4 *>(x_sorted);
    xs4[ulong(pos) * cols4 + d4] = half4(x4[ulong(tok) * cols4 + d4]);
}

// ============================================================================
// Metal 4.1 Hardware NAX Grouped MoE Prefill v5 (BM=32/64/128, BK=32, NSG=4!)
// - Gate+Up: BN=32, BK=32, NSG=4, W_tg[2][32*32] = 4.0 KB SRAM (4x occupancy, 0 spill!).
// - Down:    BN=64, BK=32, NSG=4, W_tg[2][64*32] = 8.0 KB SRAM (exact 92-TFLOPS NVFP4 layout!).
// - Dynamic BM = 32 / 64 / 128 per bucket eliminates tail-bucket FLOP waste!
// - MXFP8: dedicated 0-SRAM native hardware MXFP8 tensor_blockwise NAX kernels (tile_m=128)!
// ============================================================================

inline void ops_load_moe_w32x32_128(uint64_t base_addr, uint fmt, uint rows, uint cols,
                                    uint n0, uint k0, threadgroup half *W_tg, uint tid) {
    uint r_loc = tid >> 2; // 0..31
    uint chunk = tid & 3u; // 0..3 (4 chunks x 8 elems = 32 cols, zero loop!)
    uint rg = min(n0 + r_loc, rows - 1u);
    device const uchar *wb = reinterpret_cast<device const uchar *>(base_addr);
    threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_loc * 32u + chunk * 8u);
    if (fmt == 0u) {
        ulong w_bytes = ulong(rows) * (cols >> 1);
        uint g = (k0 >> 4) + (chunk >> 1);
        device const uint *w32 = reinterpret_cast<device const uint *>(wb + ulong(rg) * (cols >> 1));
        half sc = kQuantFp8E4M3[wb[w_bytes + ulong(rg) * (cols >> 4) + g]];
        uint pk = w32[(k0 >> 3) + chunk];
        dst4[0] = quant_decode_fp4_u16(ushort(pk & 0xFFFFu)) * sc;
        dst4[1] = quant_decode_fp4_u16(ushort(pk >> 16)) * sc;
    } else if (fmt == 1u) {
        ulong w_bytes = ulong(rows) * cols;
        uint g = k0 >> 5;
        device const uint2 *w64 = reinterpret_cast<device const uint2 *>(wb + ulong(rg) * cols);
        uint e = uint(wb[w_bytes + ulong(rg) * (cols >> 5) + g]);
        half sc = (e == 0u) ? half(0.0h) : half(as_type<float>(e << 23));
        uint2 pk = w64[(k0 >> 3) + chunk];
        dst4[0] = quant_decode_fp8_u32(pk.x) * sc;
        dst4[1] = quant_decode_fp8_u32(pk.y) * sc;
    } else {
        ulong w_bytes = ulong(rows) * (cols >> 1);
        ulong s_bytes = ulong(rows) * (cols >> 6) * 2u;
        uint g = k0 >> 6;
        device const ushort *sc_all = reinterpret_cast<device const ushort *>(wb + w_bytes);
        device const ushort *bi_all = reinterpret_cast<device const ushort *>(wb + w_bytes + s_bytes);
        device const uint *w32 = reinterpret_cast<device const uint *>(wb + ulong(rg) * (cols >> 1));
        ulong sb_idx = ulong(rg) * (cols >> 6) + g;
        half sc = half(unpack_bf16_1(sc_all[sb_idx]));
        half bi = half(unpack_bf16_1(bi_all[sb_idx]));
        uint pk = w32[(k0 >> 3) + chunk];
        dst4[0] = half4(pk & 15u, (pk >> 4) & 15u, (pk >> 8) & 15u, (pk >> 12) & 15u) * sc + bi;
        dst4[1] = half4((pk >> 16) & 15u, (pk >> 20) & 15u, (pk >> 24) & 15u, pk >> 28) * sc + bi;
    }
}

// Compile-time specialized 64x32 MoE weight tile loader (FMT: 0=NVFP4, 1=MXFP8, 2=Affine4).
template<int FMT>
inline void ops_load_moe_w64x32_fmt(uint64_t base_addr, uint rows, uint cols,
                                    uint n0, uint k0, threadgroup half *W_tg, uint tid) {
    uint r_loc = tid >> 1; // 0..63
    uint chunk = tid & 1u; // 0..1 (2 chunks x 16 elems = 32 cols, zero loop!)
    uint rg = min(n0 + r_loc, rows - 1u);
    device const uchar *wb = reinterpret_cast<device const uchar *>(base_addr);
    threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_loc * 32u + chunk * 16u);
    if constexpr (FMT == 0) {
        ulong w_bytes = ulong(rows) * (cols >> 1);
        uint g = (k0 >> 4) + chunk;
        device const uint2 *w64 = reinterpret_cast<device const uint2 *>(wb + ulong(rg) * (cols >> 1));
        half sc = kQuantFp8E4M3[wb[w_bytes + ulong(rg) * (cols >> 4) + g]];
        uint2 pk = w64[g];
        dst4[0] = quant_decode_fp4_u16(ushort(pk.x & 0xFFFFu)) * sc;
        dst4[1] = quant_decode_fp4_u16(ushort(pk.x >> 16)) * sc;
        dst4[2] = quant_decode_fp4_u16(ushort(pk.y & 0xFFFFu)) * sc;
        dst4[3] = quant_decode_fp4_u16(ushort(pk.y >> 16)) * sc;
    } else if constexpr (FMT == 1) {
        ulong w_bytes = ulong(rows) * cols;
        uint g = k0 >> 5;
        device const uint4 *w128 = reinterpret_cast<device const uint4 *>(wb + ulong(rg) * cols);
        uint e = uint(wb[w_bytes + ulong(rg) * (cols >> 5) + g]);
        half sc = (e == 0u) ? half(0.0h) : half(as_type<float>(e << 23));
        uint4 pk = w128[(k0 >> 4) + chunk];
        dst4[0] = quant_decode_fp8_u32(pk.x) * sc;
        dst4[1] = quant_decode_fp8_u32(pk.y) * sc;
        dst4[2] = quant_decode_fp8_u32(pk.z) * sc;
        dst4[3] = quant_decode_fp8_u32(pk.w) * sc;
    } else {
        ulong w_bytes = ulong(rows) * (cols >> 1);
        ulong s_bytes = ulong(rows) * (cols >> 6) * 2u;
        uint g = k0 >> 6;
        uint col_u16 = (k0 + chunk * 16u) >> 2;
        device const ushort *sc_all = reinterpret_cast<device const ushort *>(wb + w_bytes);
        device const ushort *bi_all = reinterpret_cast<device const ushort *>(wb + w_bytes + s_bytes);
        device const ushort *wr = reinterpret_cast<device const ushort *>(wb + ulong(rg) * (cols >> 1));
        ulong sb_idx = ulong(rg) * (cols >> 6) + g;
        half sc = half(unpack_bf16_1(sc_all[sb_idx]));
        half bi = half(unpack_bf16_1(bi_all[sb_idx]));
        ushort4 pk = *reinterpret_cast<device const ushort4 *>(wr + col_u16);
        dst4[0] = half4(pk.x & 15u, (pk.x >> 4) & 15u, (pk.x >> 8) & 15u, (pk.x >> 12) & 15u) * sc + bi;
        dst4[1] = half4(pk.y & 15u, (pk.y >> 4) & 15u, (pk.y >> 8) & 15u, (pk.y >> 12) & 15u) * sc + bi;
        dst4[2] = half4(pk.z & 15u, (pk.z >> 4) & 15u, (pk.z >> 8) & 15u, (pk.z >> 12) & 15u) * sc + bi;
        dst4[3] = half4(pk.w & 15u, (pk.w >> 4) & 15u, (pk.w >> 8) & 15u, (pk.w >> 12) & 15u) * sc + bi;
    }
}

// Single-accumulator, 8 KB SRAM, BM=64 BN=64 BK=32 NSG=4 (32 FP32 acc regs/thread, zero register spill!):
// Pass 1 `gate` into L1/L2-hot `mid_sorted`, Pass 2 `up` + `ops_moe_act`!
template<int FMT>
static inline void ops_moe_gu_64x64_impl(device half *x_sorted,
                                         device const OpsMoeBucket *buckets,
                                         device const OpsMoePlanePtr *planes,
                                         device half *mid_sorted,
                                         constant OpsMoeParams &p,
                                         device const uint *bucket_meta,
                                         threadgroup half (&W_tg)[2][64 * 32],
                                         uint2 tgid, uint tid) {
    uint n_bkts = (p.fixed_buckets > 0u) ? p.fixed_buckets : bucket_meta[0];
    if (tgid.y >= n_bkts) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.inter) return;
    OpsMoeBucket bk = buckets[tgid.y];
    uint n = min(bk.len, 64u);
    if (n == 0u) return;
    OpsMoePlanePtr ep = planes[bk.expert_id];

    device half *a_base = x_sorted + ulong(bk.start) * p.hidden;
    int K = int(p.hidden);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        a_base, dextents<int, 2>(32, int(n)), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>(W_tg[0], extents<int, 32, 64>());
    auto tW1 = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>(W_tg[1], extents<int, 32, 64>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();

    // Pass 1: gate
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    ops_load_moe_w64x32_fmt<FMT>(ep.gate_addr, p.inter, p.hidden, n0, 0u, W_tg[0], tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.hidden; k0 += 32u) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            a_base + k0, dextents<int, 2>(32, int(n)), array<int, 2>{1, K});
        if (buf == 0u) op.run(tA, tW0, acc);
        else           op.run(tA, tW1, acc);
        uint nk = k0 + 32u;
        if (nk < p.hidden) {
            uint nb = buf ^ 1u;
            ops_load_moe_w64x32_fmt<FMT>(ep.gate_addr, p.inter, p.hidden, n0, nk, W_tg[nb], tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf = nb;
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint c = uint(idx[0]);
            uint m = uint(idx[1]);
            if (m < n && n0 + c < p.inter) {
                mid_sorted[ulong(bk.start + m) * p.inter + n0 + c] =
                    half(clamp(acc[i] * ep.gate_scale2, -65504.0f, 65504.0f));
            }
            acc[i] = 0.0f;
        }
    }

    // Pass 2: up + fused activation reading L1/L2-hot gate tile back from mid_sorted!
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ops_load_moe_w64x32_fmt<FMT>(ep.up_addr, p.inter, p.hidden, n0, 0u, W_tg[0], tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf = 0u;
    for (uint k0 = 0u; k0 < p.hidden; k0 += 32u) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            a_base + k0, dextents<int, 2>(32, int(n)), array<int, 2>{1, K});
        if (buf == 0u) op.run(tA, tW0, acc);
        else           op.run(tA, tW1, acc);
        uint nk = k0 + 32u;
        if (nk < p.hidden) {
            uint nb = buf ^ 1u;
            ops_load_moe_w64x32_fmt<FMT>(ep.up_addr, p.inter, p.hidden, n0, nk, W_tg[nb], tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf = nb;
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint c = uint(idx[0]);
            uint m = uint(idx[1]);
            if (m < n && n0 + c < p.inter) {
                ulong moff = ulong(bk.start + m) * p.inter + n0 + c;
                float gv = float(mid_sorted[moff]);
                float uv = acc[i] * ep.up_scale2;
                mid_sorted[moff] = half(ops_moe_act(gv, uv, p.act_mode, p.gate_cap, p.up_cap));
            }
        }
    }
}

// Scaled BK=64 NVFP4 64x64 MoE weight tile loader for 2x-rate FP16-accumulator NAX (relaxed_precision=true):
// Pre-multiplies FP8 block scales by `scale_mul` (tensor_scale * 16.0f) so FP16 accumulators never overflow or underflow!
inline void ops_load_moe_nvfp4_64x64_sc(uint64_t base_addr, uint rows, uint cols,
                                        uint n0, uint k0, half scale_mul, threadgroup half *W_tg, uint tid) {
    uint r_base = tid >> 2; // 0..31
    uint chunk = tid & 3u;  // 0..3 (16 elems = 1 NVFP4 group)
    ulong w_bytes = ulong(rows) * (cols >> 1);
    uint G = cols >> 4;
    uint g = (k0 >> 4) + chunk;
    device const uchar *wb = reinterpret_cast<device const uchar *>(base_addr);
    #pragma clang loop unroll(full)
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint r_loc = r_base + pass * 32u;
        uint rg = min(n0 + r_loc, rows - 1u);
        threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_loc * 64u + chunk * 16u);
        device const uint2 *w64 = reinterpret_cast<device const uint2 *>(wb + ulong(rg) * (cols >> 1));
        half sc = kQuantFp8E4M3[wb[w_bytes + ulong(rg) * G + g]] * scale_mul;
        uint2 pk = w64[g];
        dst4[0] = quant_decode_fp4_u16(ushort(pk.x & 0xFFFFu)) * sc;
        dst4[1] = quant_decode_fp4_u16(ushort(pk.x >> 16)) * sc;
        dst4[2] = quant_decode_fp4_u16(ushort(pk.y & 0xFFFFu)) * sc;
        dst4[3] = quant_decode_fp4_u16(ushort(pk.y >> 16)) * sc;
    }
}

// 2x-Rate FP16-Accumulator (relaxed_precision=true) Fused Dual-Accumulator NVFP4 Gate+Up NAX!
// 3-tier BM = 64 / 32 / 16 specialization eliminates empty tail-bucket FLOPs with 0 register bloat!
template <int BM>
inline void ops_moe_gu_nvfp4_nax_impl(device half *x_sorted,
                                      device const OpsMoeBucket *buckets,
                                      device const OpsMoePlanePtr *planes,
                                      device half *mid_sorted,
                                      constant OpsMoeParams &p,
                                      device const uint *bucket_meta,
                                      threadgroup half *W_g,
                                      threadgroup half *W_u,
                                      uint2 tgid,
                                      uint tid) {
    uint b_off = 0u, b_cnt = 0u;
    if (p.fixed_buckets > 0u) {
        if constexpr (BM != 64) return;
        b_cnt = p.fixed_buckets;
    } else if constexpr (BM == 64) {
        b_off = 0u;
        b_cnt = bucket_meta[1];
    } else if constexpr (BM == 32) {
        b_off = bucket_meta[1];
        b_cnt = bucket_meta[2];
    } else {
        b_off = bucket_meta[1] + bucket_meta[2];
        b_cnt = bucket_meta[3];
    }
    if (tgid.y >= b_cnt) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.inter) return;
    OpsMoeBucket bk = buckets[b_off + tgid.y];
    uint n = min(bk.len, uint(BM));
    int n_rem = min(64, int(p.inter) - int(n0));
    if (n == 0u || n_rem <= 0) return;
    OpsMoePlanePtr ep = planes[bk.expert_id];

    device half *a_base = x_sorted + ulong(bk.start) * p.hidden;
    int K = int(p.hidden);
    half g_mul = half(ep.gate_scale2 * 16.0f);
    half u_mul = half(ep.up_scale2 * 16.0f);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, 64, 64, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        a_base, dextents<int, 2>(64, int(n)), array<int, 2>{1, K});
    auto tWg = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(W_g, extents<int, 64, 64>());
    auto tWu = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(W_u, extents<int, 64, 64>());
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tWg), half>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tWu), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) { acc_g[i] = 0.0h; acc_u[i] = 0.0h; }
    }

    ops_load_moe_nvfp4_64x64_sc(ep.gate_addr, p.inter, p.hidden, n0, 0u, g_mul, W_g, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0u; k0 < p.hidden; k0 += 64u) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            a_base + k0, dextents<int, 2>(64, int(n)), array<int, 2>{1, K});
        op.run(tA, tWg, acc_g);
        ops_load_moe_nvfp4_64x64_sc(ep.up_addr, p.inter, p.hidden, n0, k0, u_mul, W_u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tWu, acc_u);
        uint nk = k0 + 64u;
        if (nk < p.hidden) {
            ops_load_moe_nvfp4_64x64_sc(ep.gate_addr, p.inter, p.hidden, n0, nk, g_mul, W_g, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) {
            float gv = float(acc_g[i]) * 0.0625f;
            float uv = float(acc_u[i]) * 0.0625f;
            acc_g[i] = half(ops_moe_act(gv, uv, p.act_mode, p.gate_cap, p.up_cap));
        }
    }
    auto tMid = tensor<device half, dextents<int, 2>, tensor_inline>(
        mid_sorted + ulong(bk.start) * p.inter + n0, dextents<int, 2>(n_rem, int(n)), array<int, 2>{1, int(p.inter)});
    acc_g.store(tMid);
}

kernel void ops_moe_grouped_gate_up_nvfp4_nax(device half *x_sorted [[buffer(0)]],
                                              device const uint *sorted_slots [[buffer(1)]],
                                              device const OpsMoeBucket *buckets [[buffer(2)]],
                                              device const OpsMoePlanePtr *planes [[buffer(3)]],
                                              device half *mid_sorted [[buffer(4)]],
                                              constant OpsMoeParams &p [[buffer(5)]],
                                              device const uint *bucket_meta [[buffer(6)]],
                                              uint2 tgid [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]]) {
    (void)sorted_slots;
    threadgroup half W_g[64 * 64];
    threadgroup half W_u[64 * 64];
    ops_moe_gu_nvfp4_nax_impl<64>(x_sorted, buckets, planes, mid_sorted, p, bucket_meta, W_g, W_u, tgid, tid);
}

kernel void ops_moe_grouped_gate_up_nvfp4_nax_32(device half *x_sorted [[buffer(0)]],
                                                 device const uint *sorted_slots [[buffer(1)]],
                                                 device const OpsMoeBucket *buckets [[buffer(2)]],
                                                 device const OpsMoePlanePtr *planes [[buffer(3)]],
                                                 device half *mid_sorted [[buffer(4)]],
                                                 constant OpsMoeParams &p [[buffer(5)]],
                                                 device const uint *bucket_meta [[buffer(6)]],
                                                 uint2 tgid [[threadgroup_position_in_grid]],
                                                 uint tid [[thread_index_in_threadgroup]]) {
    (void)sorted_slots;
    threadgroup half W_g[64 * 64];
    threadgroup half W_u[64 * 64];
    ops_moe_gu_nvfp4_nax_impl<32>(x_sorted, buckets, planes, mid_sorted, p, bucket_meta, W_g, W_u, tgid, tid);
}

kernel void ops_moe_grouped_gate_up_nvfp4_nax_16(device half *x_sorted [[buffer(0)]],
                                                 device const uint *sorted_slots [[buffer(1)]],
                                                 device const OpsMoeBucket *buckets [[buffer(2)]],
                                                 device const OpsMoePlanePtr *planes [[buffer(3)]],
                                                 device half *mid_sorted [[buffer(4)]],
                                                 constant OpsMoeParams &p [[buffer(5)]],
                                                 device const uint *bucket_meta [[buffer(6)]],
                                                 uint2 tgid [[threadgroup_position_in_grid]],
                                                 uint tid [[thread_index_in_threadgroup]]) {
    (void)sorted_slots;
    threadgroup half W_g[64 * 64];
    threadgroup half W_u[64 * 64];
    ops_moe_gu_nvfp4_nax_impl<16>(x_sorted, buckets, planes, mid_sorted, p, bucket_meta, W_g, W_u, tgid, tid);
}

kernel void ops_moe_grouped_gate_up_nax(device half *x_sorted [[buffer(0)]],
                                        device const uint *sorted_slots [[buffer(1)]],
                                        device const OpsMoeBucket *buckets [[buffer(2)]],
                                        device const OpsMoePlanePtr *planes [[buffer(3)]],
                                        device half *mid_sorted [[buffer(4)]],
                                        constant OpsMoeParams &p [[buffer(5)]],
                                        device const uint *bucket_meta [[buffer(6)]],
                                        uint2 tgid [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    (void)sorted_slots;
    threadgroup half W_tg[2][64 * 32]; // 8.0 KB double-buffered weights!
    if (p.fmt == 0u)      ops_moe_gu_64x64_impl<0>(x_sorted, buckets, planes, mid_sorted, p, bucket_meta, W_tg, tgid, tid);
    else if (p.fmt == 1u) ops_moe_gu_64x64_impl<1>(x_sorted, buckets, planes, mid_sorted, p, bucket_meta, W_tg, tgid, tid);
    else                  ops_moe_gu_64x64_impl<2>(x_sorted, buckets, planes, mid_sorted, p, bucket_meta, W_tg, tgid, tid);
}

template<int FMT>
static inline void ops_moe_dn_64x64_impl(device half *mid_sorted,
                                         device const uint *sorted_slots,
                                         device const float *top_wts,
                                         device const OpsMoeBucket *buckets,
                                         device const OpsMoePlanePtr *planes,
                                         device half *slot_out,
                                         constant OpsMoeParams &p,
                                         device const uint *bucket_meta,
                                         threadgroup half (&W_tg)[2][64 * 32],
                                         uint2 tgid, uint tid) {
    uint n_bkts = (p.fixed_buckets > 0u) ? p.fixed_buckets : bucket_meta[0];
    if (tgid.y >= n_bkts) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.hidden) return;
    OpsMoeBucket bk = buckets[tgid.y];
    uint n = min(bk.len, 64u);
    if (n == 0u) return;
    OpsMoePlanePtr ep = planes[bk.expert_id];

    device half *m_base = mid_sorted + ulong(bk.start) * p.inter;
    int K = int(p.inter);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        m_base, dextents<int, 2>(32, int(n)), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>(W_tg[0], extents<int, 32, 64>());
    auto tW1 = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>(W_tg[1], extents<int, 32, 64>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    ops_load_moe_w64x32_fmt<FMT>(ep.down_addr, p.hidden, p.inter, n0, 0u, W_tg[0], tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.inter; k0 += 32u) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            m_base + k0, dextents<int, 2>(32, int(n)), array<int, 2>{1, K});
        if (buf == 0u) op.run(tA, tW0, acc);
        else           op.run(tA, tW1, acc);
        uint nk = k0 + 32u;
        if (nk < p.inter) {
            uint nb = buf ^ 1u;
            ops_load_moe_w64x32_fmt<FMT>(ep.down_addr, p.hidden, p.inter, n0, nk, W_tg[nb], tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf = nb;
        }
    }

    if ((p.fuse_flags & 32u) != 0u) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                uint c = uint(idx[0]);
                uint m = uint(idx[1]);
                if (m < n && n0 + c < p.hidden) {
                    slot_out[ulong(bk.start + m) * p.hidden + n0 + c] = half(acc[i] * ep.down_scale2);
                }
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                uint c = uint(idx[0]);
                uint m = uint(idx[1]);
                if (m < n && n0 + c < p.hidden) {
                    uint sl = sorted_slots[bk.start + m];
                    slot_out[ulong(sl) * p.hidden + n0 + c] = half(acc[i] * (top_wts[sl] * ep.down_scale2));
                }
            }
        }
    }
}

// 2x-Rate FP16-Accumulator (relaxed_precision=true) 3-tier BM=64/32/16 NVFP4 Down NAX!
template <int BM>
inline void ops_moe_dn_nvfp4_nax_impl(device half *mid_sorted,
                                      device const uint *sorted_slots,
                                      device const float *top_wts,
                                      device const OpsMoeBucket *buckets,
                                      device const OpsMoePlanePtr *planes,
                                      device half *slot_out,
                                      constant OpsMoeParams &p,
                                      device const uint *bucket_meta,
                                      threadgroup half (*W_tg)[64 * 64],
                                      uint2 tgid,
                                      uint tid) {
    uint b_off = 0u, b_cnt = 0u;
    if (p.fixed_buckets > 0u) {
        if constexpr (BM != 64) return;
        b_cnt = p.fixed_buckets;
    } else if constexpr (BM == 64) {
        b_off = 0u;
        b_cnt = bucket_meta[1];
    } else if constexpr (BM == 32) {
        b_off = bucket_meta[1];
        b_cnt = bucket_meta[2];
    } else {
        b_off = bucket_meta[1] + bucket_meta[2];
        b_cnt = bucket_meta[3];
    }
    if (tgid.y >= b_cnt) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.hidden) return;
    OpsMoeBucket bk = buckets[b_off + tgid.y];
    uint n = min(bk.len, uint(BM));
    int n_rem = min(64, int(p.hidden) - int(n0));
    if (n == 0u || n_rem <= 0) return;
    OpsMoePlanePtr ep = planes[bk.expert_id];

    device half *m_base = mid_sorted + ulong(bk.start) * p.inter;
    int K = int(p.inter);
    half d_mul = half(ep.down_scale2 * 16.0f);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, 64, 64, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        m_base, dextents<int, 2>(64, int(n)), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(W_tg[0], extents<int, 64, 64>());
    auto tW1 = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(W_tg[1], extents<int, 64, 64>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0h;

    ops_load_moe_nvfp4_64x64_sc(ep.down_addr, p.hidden, p.inter, n0, 0u, d_mul, W_tg[0], tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.inter; k0 += 64u) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            m_base + k0, dextents<int, 2>(64, int(n)), array<int, 2>{1, K});
        if (buf == 0u) op.run(tA, tW0, acc);
        else           op.run(tA, tW1, acc);
        uint nk = k0 + 64u;
        if (nk < p.inter) {
            uint nb = buf ^ 1u;
            ops_load_moe_nvfp4_64x64_sc(ep.down_addr, p.hidden, p.inter, n0, nk, d_mul, W_tg[nb], tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf = nb;
        }
    }

    if ((p.fuse_flags & 32u) != 0u) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = half(float(acc[i]) * 0.0625f);
        }
        auto tOut = tensor<device half, dextents<int, 2>, tensor_inline>(
            slot_out + ulong(bk.start) * p.hidden + n0, dextents<int, 2>(n_rem, int(n)), array<int, 2>{1, int(p.hidden)});
        acc.store(tOut);
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                uint c = uint(idx[0]);
                uint m = uint(idx[1]);
                if (m < n && n0 + c < p.hidden) {
                    uint sl = sorted_slots[bk.start + m];
                    slot_out[ulong(sl) * p.hidden + n0 + c] = half(float(acc[i]) * (top_wts[sl] * 0.0625f));
                }
            }
        }
    }
}

kernel void ops_moe_grouped_down_nvfp4_nax(device half *mid_sorted [[buffer(0)]],
                                           device const uint *sorted_slots [[buffer(1)]],
                                           device const float *top_wts [[buffer(2)]],
                                           device const OpsMoeBucket *buckets [[buffer(3)]],
                                           device const OpsMoePlanePtr *planes [[buffer(4)]],
                                           device half *slot_out [[buffer(5)]],
                                           constant OpsMoeParams &p [[buffer(6)]],
                                           device const uint *bucket_meta [[buffer(7)]],
                                           uint2 tgid [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    ops_moe_dn_nvfp4_nax_impl<64>(mid_sorted, sorted_slots, top_wts, buckets, planes, slot_out, p, bucket_meta, W_tg, tgid, tid);
}

kernel void ops_moe_grouped_down_nvfp4_nax_32(device half *mid_sorted [[buffer(0)]],
                                              device const uint *sorted_slots [[buffer(1)]],
                                              device const float *top_wts [[buffer(2)]],
                                              device const OpsMoeBucket *buckets [[buffer(3)]],
                                              device const OpsMoePlanePtr *planes [[buffer(4)]],
                                              device half *slot_out [[buffer(5)]],
                                              constant OpsMoeParams &p [[buffer(6)]],
                                              device const uint *bucket_meta [[buffer(7)]],
                                              uint2 tgid [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    ops_moe_dn_nvfp4_nax_impl<32>(mid_sorted, sorted_slots, top_wts, buckets, planes, slot_out, p, bucket_meta, W_tg, tgid, tid);
}

kernel void ops_moe_grouped_down_nvfp4_nax_16(device half *mid_sorted [[buffer(0)]],
                                              device const uint *sorted_slots [[buffer(1)]],
                                              device const float *top_wts [[buffer(2)]],
                                              device const OpsMoeBucket *buckets [[buffer(3)]],
                                              device const OpsMoePlanePtr *planes [[buffer(4)]],
                                              device half *slot_out [[buffer(5)]],
                                              constant OpsMoeParams &p [[buffer(6)]],
                                              device const uint *bucket_meta [[buffer(7)]],
                                              uint2 tgid [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    ops_moe_dn_nvfp4_nax_impl<16>(mid_sorted, sorted_slots, top_wts, buckets, planes, slot_out, p, bucket_meta, W_tg, tgid, tid);
}

kernel void ops_moe_grouped_down_nax(device half *mid_sorted [[buffer(0)]],
                                     device const uint *sorted_slots [[buffer(1)]],
                                     device const float *top_wts [[buffer(2)]],
                                     device const OpsMoeBucket *buckets [[buffer(3)]],
                                     device const OpsMoePlanePtr *planes [[buffer(4)]],
                                     device half *slot_out [[buffer(5)]],
                                     constant OpsMoeParams &p [[buffer(6)]],
                                     device const uint *bucket_meta [[buffer(7)]],
                                     uint2 tgid [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 32]; // 8.0 KB double-buffered weights!
    if (p.fmt == 0u)      ops_moe_dn_64x64_impl<0>(mid_sorted, sorted_slots, top_wts, buckets, planes, slot_out, p, bucket_meta, W_tg, tgid, tid);
    else if (p.fmt == 1u) ops_moe_dn_64x64_impl<1>(mid_sorted, sorted_slots, top_wts, buckets, planes, slot_out, p, bucket_meta, W_tg, tgid, tid);
    else                  ops_moe_dn_64x64_impl<2>(mid_sorted, sorted_slots, top_wts, buckets, planes, slot_out, p, bucket_meta, W_tg, tgid, tid);
}

// ============================================================================
// Metal 4.1 BM=16 BN=64 BK=32 FP32-Accumulator Small-Batch NAX MoE (count = 1..=16)
// Shared across NVFP4 (FMT=0), MXFP8 (FMT=1), and Affine4 (FMT=2)!
// - 10.1 KB threadgroup SRAM (3 TGs/core = 120 concurrent TGs = 480 SIMDs!)
// - Zero ops_moe_gather_x pass: stages A directly from x_h / mid (1 half4/thread!)
// - Dual FP32 acc (16 regs/thread total) overlaps Gate MMA with Up weight load
//   and Up MMA with next Gate + next A load!
// - Zero duplicate weight reads across count = 1..=16 (tile_m = 16, 1 bucket/expert)!
// - relaxed_precision = false (FP32 MMA acc): bit-exact across count = 1..=16!
// ============================================================================
template<int FMT>
static inline void ops_moe_gu_nax16_f32_impl(device const uchar *x_raw,
                                             device const uint *sorted_slots,
                                             device const OpsMoeBucket *buckets,
                                             device const OpsMoePlanePtr *planes,
                                             device half *mid,
                                             constant OpsMoeParams &p,
                                             device const uint *bucket_meta,
                                             threadgroup half (&W_tg)[2][64 * 32],
                                             threadgroup half (&A_tg)[2][16 * 32],
                                             threadgroup uint *s_tg,
                                             uint2 tgid, uint tid) {
    uint n_bkts = (p.fixed_buckets > 0u) ? p.fixed_buckets : bucket_meta[0];
    if (tgid.y >= n_bkts) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.inter) return;
    OpsMoeBucket bk = buckets[tgid.y];
    uint n = min(bk.len, 16u);
    if (n == 0u) return;

    uint cols = p.hidden;
    uint cols4 = cols >> 2;
    uint r = tid >> 3;   // 0..15 (slot row within bucket)
    uint c4 = tid & 7u;  // 0..7 (8 x half4 = 32 halfs = BK)
    OpsMoePlanePtr ep = planes[bk.expert_id];
    uint my_b = 0u;
    if (r < n) {
        uint my_s = sorted_slots[bk.start + r];
        my_b = (my_s / p.top_k) * cols4;
        if (c4 == 0u) s_tg[r] = my_s;
    }

    device const half4 *xh4 = reinterpret_cast<device const half4 *>(x_raw);
    threadgroup half4 *a0_4 = reinterpret_cast<threadgroup half4 *>(A_tg[0]);
    threadgroup half4 *a1_4 = reinterpret_cast<threadgroup half4 *>(A_tg[1]);
    ops_load_moe_w64x32_fmt<FMT>(ep.gate_addr, p.inter, cols, n0, 0u, W_tg[0], tid);
    a0_4[tid] = (r < n) ? xh4[my_b + c4] : half4(0.0h);
    if (r >= n) a1_4[tid] = half4(0.0h);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 64, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA0 = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>(A_tg[0], extents<int, 32, 16>());
    auto tA1 = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>(A_tg[1], extents<int, 32, 16>());
    auto tW0 = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>(W_tg[0], extents<int, 32, 64>());
    auto tW1 = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>(W_tg[1], extents<int, 32, 64>());
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW1), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }
    }

    uint cur = 0u;
    for (uint k0 = 0u; k0 < cols; k0 += 32u) {
        if (cur == 0u) op.run(tA0, tW0, acc_g);
        else           op.run(tA1, tW0, acc_g);
        ops_load_moe_w64x32_fmt<FMT>(ep.up_addr, p.inter, cols, n0, k0, W_tg[1], tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (cur == 0u) op.run(tA0, tW1, acc_u);
        else           op.run(tA1, tW1, acc_u);
        uint nk = k0 + 32u;
        if (nk < cols) {
            uint nb = cur ^ 1u;
            ops_load_moe_w64x32_fmt<FMT>(ep.gate_addr, p.inter, cols, n0, nk, W_tg[0], tid);
            if (r < n) {
                reinterpret_cast<threadgroup half4 *>(A_tg[nb])[tid] = xh4[my_b + (nk >> 2) + c4];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cur = nb;
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) {
            auto idx = acc_g.get_multidimensional_index(i);
            uint c = uint(idx[0]);
            uint m = uint(idx[1]);
            if (m < n && n0 + c < p.inter) {
                float gv = acc_g[i] * ep.gate_scale2;
                float uv = acc_u[i] * ep.up_scale2;
                mid[ulong(s_tg[m]) * p.inter + n0 + c] =
                    half(ops_moe_act(gv, uv, p.act_mode, p.gate_cap, p.up_cap));
            }
        }
    }
}

template<int FMT>
static inline void ops_moe_dn_nax16_f32_impl(device const half *mid,
                                             device const uint *sorted_slots,
                                             device const float *top_wts,
                                             device const OpsMoeBucket *buckets,
                                             device const OpsMoePlanePtr *planes,
                                             device float *slot_out_f,
                                             constant OpsMoeParams &p,
                                             device const uint *bucket_meta,
                                             threadgroup half (&W_tg)[2][64 * 32],
                                             threadgroup half (&A_tg)[2][16 * 32],
                                             threadgroup uint *s_tg,
                                             threadgroup float *sc_tg,
                                             uint2 tgid, uint tid) {
    uint n_bkts = (p.fixed_buckets > 0u) ? p.fixed_buckets : bucket_meta[0];
    if (tgid.y >= n_bkts) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.hidden) return;
    OpsMoeBucket bk = buckets[tgid.y];
    uint n = min(bk.len, 16u);
    if (n == 0u) return;

    uint cols = p.inter;
    uint cols4 = cols >> 2;
    uint r = tid >> 3;
    uint c4 = tid & 7u;
    OpsMoePlanePtr ep = planes[bk.expert_id];
    uint my_m = 0u;
    if (r < n) {
        uint my_s = sorted_slots[bk.start + r];
        my_m = my_s * cols4;
        if (c4 == 0u) {
            s_tg[r] = my_s;
            sc_tg[r] = top_wts[my_s] * ep.down_scale2;
        }
    }

    device const half4 *m4 = reinterpret_cast<device const half4 *>(mid);
    threadgroup half4 *a0_4 = reinterpret_cast<threadgroup half4 *>(A_tg[0]);
    threadgroup half4 *a1_4 = reinterpret_cast<threadgroup half4 *>(A_tg[1]);
    ops_load_moe_w64x32_fmt<FMT>(ep.down_addr, p.hidden, cols, n0, 0u, W_tg[0], tid);
    a0_4[tid] = (r < n) ? m4[my_m + c4] : half4(0.0h);
    if (r >= n) a1_4[tid] = half4(0.0h);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 64, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA0 = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>(A_tg[0], extents<int, 32, 16>());
    auto tA1 = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>(A_tg[1], extents<int, 32, 16>());
    auto tW0 = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>(W_tg[0], extents<int, 32, 64>());
    auto tW1 = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>(W_tg[1], extents<int, 32, 64>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    uint buf = 0u;
    for (uint k0 = 0u; k0 < cols; k0 += 32u) {
        if (buf == 0u) op.run(tA0, tW0, acc);
        else           op.run(tA1, tW1, acc);
        uint nk = k0 + 32u;
        if (nk < cols) {
            uint nb = buf ^ 1u;
            ops_load_moe_w64x32_fmt<FMT>(ep.down_addr, p.hidden, cols, n0, nk, W_tg[nb], tid);
            if (r < n) {
                reinterpret_cast<threadgroup half4 *>(A_tg[nb])[tid] = m4[my_m + (nk >> 2) + c4];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf = nb;
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint c = uint(idx[0]);
            uint m = uint(idx[1]);
            if (m < n && n0 + c < p.hidden) {
                slot_out_f[ulong(s_tg[m]) * p.hidden + n0 + c] = acc[i] * sc_tg[m];
            }
        }
    }
}

kernel void ops_moe_gu_nvfp4_nax16_f32(device const uchar *x_raw [[buffer(0)]],
                                       device const uint *sorted_slots [[buffer(1)]],
                                       device const OpsMoeBucket *buckets [[buffer(2)]],
                                       device const OpsMoePlanePtr *planes [[buffer(3)]],
                                       device half *mid [[buffer(4)]],
                                       constant OpsMoeParams &p [[buffer(5)]],
                                       device const uint *bucket_meta [[buffer(6)]],
                                       uint2 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 32];
    threadgroup half A_tg[2][16 * 32];
    threadgroup uint s_tg[16];
    ops_moe_gu_nax16_f32_impl<0>(x_raw, sorted_slots, buckets, planes, mid, p, bucket_meta, W_tg, A_tg, s_tg, tgid, tid);
}

kernel void ops_moe_gu_mxfp8_nax16_f32(device const uchar *x_raw [[buffer(0)]],
                                       device const uint *sorted_slots [[buffer(1)]],
                                       device const OpsMoeBucket *buckets [[buffer(2)]],
                                       device const OpsMoePlanePtr *planes [[buffer(3)]],
                                       device half *mid [[buffer(4)]],
                                       constant OpsMoeParams &p [[buffer(5)]],
                                       device const uint *bucket_meta [[buffer(6)]],
                                       uint2 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 32];
    threadgroup half A_tg[2][16 * 32];
    threadgroup uint s_tg[16];
    ops_moe_gu_nax16_f32_impl<1>(x_raw, sorted_slots, buckets, planes, mid, p, bucket_meta, W_tg, A_tg, s_tg, tgid, tid);
}

kernel void ops_moe_gu_aff4_nax16_f32(device const uchar *x_raw [[buffer(0)]],
                                      device const uint *sorted_slots [[buffer(1)]],
                                      device const OpsMoeBucket *buckets [[buffer(2)]],
                                      device const OpsMoePlanePtr *planes [[buffer(3)]],
                                      device half *mid [[buffer(4)]],
                                      constant OpsMoeParams &p [[buffer(5)]],
                                      device const uint *bucket_meta [[buffer(6)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 32];
    threadgroup half A_tg[2][16 * 32];
    threadgroup uint s_tg[16];
    ops_moe_gu_nax16_f32_impl<2>(x_raw, sorted_slots, buckets, planes, mid, p, bucket_meta, W_tg, A_tg, s_tg, tgid, tid);
}

kernel void ops_moe_dn_nvfp4_nax16_f32(device const half *mid [[buffer(0)]],
                                       device const uint *sorted_slots [[buffer(1)]],
                                       device const float *top_wts [[buffer(2)]],
                                       device const OpsMoeBucket *buckets [[buffer(3)]],
                                       device const OpsMoePlanePtr *planes [[buffer(4)]],
                                       device float *slot_out_f [[buffer(5)]],
                                       constant OpsMoeParams &p [[buffer(6)]],
                                       device const uint *bucket_meta [[buffer(7)]],
                                       uint2 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 32];
    threadgroup half A_tg[2][16 * 32];
    threadgroup uint s_tg[16];
    threadgroup float sc_tg[16];
    ops_moe_dn_nax16_f32_impl<0>(mid, sorted_slots, top_wts, buckets, planes, slot_out_f, p, bucket_meta, W_tg, A_tg, s_tg, sc_tg, tgid, tid);
}

kernel void ops_moe_dn_mxfp8_nax16_f32(device const half *mid [[buffer(0)]],
                                       device const uint *sorted_slots [[buffer(1)]],
                                       device const float *top_wts [[buffer(2)]],
                                       device const OpsMoeBucket *buckets [[buffer(3)]],
                                       device const OpsMoePlanePtr *planes [[buffer(4)]],
                                       device float *slot_out_f [[buffer(5)]],
                                       constant OpsMoeParams &p [[buffer(6)]],
                                       device const uint *bucket_meta [[buffer(7)]],
                                       uint2 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 32];
    threadgroup half A_tg[2][16 * 32];
    threadgroup uint s_tg[16];
    threadgroup float sc_tg[16];
    ops_moe_dn_nax16_f32_impl<1>(mid, sorted_slots, top_wts, buckets, planes, slot_out_f, p, bucket_meta, W_tg, A_tg, s_tg, sc_tg, tgid, tid);
}

kernel void ops_moe_dn_aff4_nax16_f32(device const half *mid [[buffer(0)]],
                                      device const uint *sorted_slots [[buffer(1)]],
                                      device const float *top_wts [[buffer(2)]],
                                      device const OpsMoeBucket *buckets [[buffer(3)]],
                                      device const OpsMoePlanePtr *planes [[buffer(4)]],
                                      device float *slot_out_f [[buffer(5)]],
                                      constant OpsMoeParams &p [[buffer(6)]],
                                      device const uint *bucket_meta [[buffer(7)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 32];
    threadgroup half A_tg[2][16 * 32];
    threadgroup uint s_tg[16];
    threadgroup float sc_tg[16];
    ops_moe_dn_nax16_f32_impl<2>(mid, sorted_slots, top_wts, buckets, planes, slot_out_f, p, bucket_meta, W_tg, A_tg, s_tg, sc_tg, tgid, tid);
}

// Hardware native MXFP8 (0-SRAM, zero software dequant, 1 accumulator = 32 regs/thread!) grouped MoE gate+up & down NAX kernels (tile_m=64, BN=64).
#if __METAL_VERSION__ >= 410 && defined(__HAVE_PACKED_NUMERIC__)
// 0-SRAM 2x-Rate FP16-Accumulator (relaxed_precision=true) Hardware Native MXFP8 Gate+Up & Down NAX!
kernel void ops_moe_grouped_gate_up_mxfp8_nax(device half *x_sorted [[buffer(0)]],
                                              device const uint *sorted_slots [[buffer(1)]],
                                              device const OpsMoeBucket *buckets [[buffer(2)]],
                                              device const OpsMoePlanePtr *planes [[buffer(3)]],
                                              device half *mid_sorted [[buffer(4)]],
                                              constant OpsMoeParams &p [[buffer(5)]],
                                              device const uint *bucket_meta [[buffer(6)]],
                                              uint2 tgid [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]]) {
    (void)sorted_slots; (void)tid;
    uint n_bkts = (p.fixed_buckets > 0u) ? p.fixed_buckets : bucket_meta[0];
    if (tgid.y >= n_bkts) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.inter) return;
    OpsMoeBucket bk = buckets[tgid.y];
    uint n = min(bk.len, 64u);
    uint n_rem = min(64u, p.inter - n0);
    if (n == 0u || n_rem == 0u) return;
    OpsMoePlanePtr ep = planes[bk.expert_id];

    int K = int(p.hidden);
    ulong w_bytes = ulong(p.inter) * p.hidden;
    device uchar *gb = reinterpret_cast<device uchar *>(ep.gate_addr);
    device uchar *ub = reinterpret_cast<device uchar *>(ep.up_addr);
    auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_sorted + ulong(bk.start) * p.hidden, dextents<int, 2>(K, int(n)), array<int, 2>{1, K});
    auto sg_sc = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(
        gb + w_bytes + ulong(n0) * (p.hidden >> 5));
    auto su_sc = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(
        ub + w_bytes + ulong(n0) * (p.hidden >> 5));
    using WPtr = typename tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline,
                                 tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>::data_handle_type;
    auto tG = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline,
                     tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        reinterpret_cast<WPtr>(gb + ulong(n0) * p.hidden), dextents<int, 2>(K, int(n_rem)), array<int, 2>{1, K}, sg_sc);
    auto tU = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline,
                     tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        reinterpret_cast<WPtr>(ub + ulong(n0) * p.hidden), dextents<int, 2>(K, int(n_rem)), array<int, 2>{1, K}, su_sc);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tG), half>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tU), half>();
    op.run(tA, tG, acc_g);
    op.run(tA, tU, acc_u);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) {
            float gv = float(acc_g[i]) * ep.gate_scale2;
            float uv = float(acc_u[i]) * ep.up_scale2;
            acc_g[i] = half(ops_moe_act(gv, uv, p.act_mode, p.gate_cap, p.up_cap));
        }
    }
    auto tMid = tensor<device half, dextents<int, 2>, tensor_inline>(
        mid_sorted + ulong(bk.start) * p.inter + n0, dextents<int, 2>(int(n_rem), int(n)), array<int, 2>{1, int(p.inter)});
    acc_g.store(tMid);
}

kernel void ops_moe_grouped_down_mxfp8_nax(device half *mid_sorted [[buffer(0)]],
                                           device const uint *sorted_slots [[buffer(1)]],
                                           device const float *top_wts [[buffer(2)]],
                                           device const OpsMoeBucket *buckets [[buffer(3)]],
                                           device const OpsMoePlanePtr *planes [[buffer(4)]],
                                           device half *slot_out [[buffer(5)]],
                                           constant OpsMoeParams &p [[buffer(6)]],
                                           device const uint *bucket_meta [[buffer(7)]],
                                           uint2 tgid [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]]) {
    (void)tid;
    uint n_bkts = (p.fixed_buckets > 0u) ? p.fixed_buckets : bucket_meta[0];
    if (tgid.y >= n_bkts) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.hidden) return;
    OpsMoeBucket bk = buckets[tgid.y];
    uint n = min(bk.len, 64u);
    uint n_rem = min(64u, p.hidden - n0);
    if (n == 0u || n_rem == 0u) return;
    OpsMoePlanePtr ep = planes[bk.expert_id];

    int K = int(p.inter);
    ulong w_bytes = ulong(p.hidden) * p.inter;
    device uchar *db = reinterpret_cast<device uchar *>(ep.down_addr);
    auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
        mid_sorted + ulong(bk.start) * p.inter, dextents<int, 2>(K, int(n)), array<int, 2>{1, K});
    auto sd_sc = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(
        db + w_bytes + ulong(n0) * (p.inter >> 5));
    using WPtr = typename tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline,
                                 tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>::data_handle_type;
    auto tD = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline,
                     tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        reinterpret_cast<WPtr>(db + ulong(n0) * p.inter), dextents<int, 2>(K, int(n_rem)), array<int, 2>{1, K}, sd_sc);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tD), half>();
    op.run(tA, tD, acc);
    if ((p.fuse_flags & 32u) != 0u) {
        if (ep.down_scale2 != 1.0f) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) acc[i] = half(float(acc[i]) * ep.down_scale2);
            }
        }
        auto tOut = tensor<device half, dextents<int, 2>, tensor_inline>(
            slot_out + ulong(bk.start) * p.hidden + n0, dextents<int, 2>(int(n_rem), int(n)), array<int, 2>{1, int(p.hidden)});
        acc.store(tOut);
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                uint c = uint(idx[0]);
                uint m = uint(idx[1]);
                if (m < n && n0 + c < p.hidden) {
                    uint sl = sorted_slots[bk.start + m];
                    slot_out[ulong(sl) * p.hidden + n0 + c] = half(float(acc[i]) * (top_wts[sl] * ep.down_scale2));
                }
            }
        }
    }
}
#endif

// ============================================================================
// Metal 4.1 Hardware NAX FlashAttention (`ops_attn_flash_nax`)
// Shared across all ops-based architectures! Handles arbitrary GQA ratios
// (including gqa=3, gqa=8, etc.), head_dim = 64 or 128, FP16 & INT8 KV cache,
// full causal & circular sliding window, banded relative bias, attention sinks,
// and fused output sigmoid gating in 22.4 KB threadgroup SRAM (2x TG/core).
// ============================================================================
kernel void ops_attn_flash_nax(device const float *q_buf [[buffer(0)]],
                               device const uchar *k_cache [[buffer(1)]],
                               device const uchar *v_cache [[buffer(2)]],
                               device const half *k_scales [[buffer(3)]],
                               device const half *v_scales [[buffer(4)]],
                               device const float *rel_q [[buffer(5)]],
                               device const float *rel_proj [[buffer(6)]],
                               device const float *sinks [[buffer(7)]],
                               device const float *gate [[buffer(8)]],
                               device float *out [[buffer(9)]],
                               constant OpsAttnParams &p [[buffer(10)]],
                               uint2 tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 32, BK = 64, BD = 64, NSG = 4;
    uint kh = tgid.y;
    if (kh >= p.nk) return;
    uint hd = p.head_dim;
    if (hd != 64u && hd != 128u) return;
    int d_chunks = int(hd >> 6);
    uint gqa = p.nq / p.nk;
    uint total_q = p.count * gqa;
    uint tile_q0 = tgid.x * uint(BM);
    if (tile_q0 >= total_q) return;

    threadgroup half tg_q[BM * 128];   // 8 KB
    threadgroup union {
        half kv[BK * BD];              // 8 KB (staged K or V chunk)
        float s[BM * BK];              // 8 KB (Q@K^T scores or O epilogue)
    } sh;
    threadgroup half tg_p[BM * BK];    // 4 KB
    threadgroup half tg_rq[BM * 16];   // 1 KB (d_rel <= 16)
    threadgroup half4 tg_rp[96 * 4];   // 3 KB (staged unique rel_proj window -> cuts 77 GB device loads!)
    threadgroup float tg_m[BM];
    threadgroup float tg_l[BM];
    threadgroup float tg_alpha[BM];
    threadgroup uint tg_qpos[BM];
    threadgroup uint tg_klo[BM];

    uint first_t = tile_q0 / gqa;
    uint last_q = min(tile_q0 + uint(BM - 1), total_q - 1u);
    uint last_t = last_q / gqa;
    uint first_qpos = p.base_pos + first_t;
    uint last_qpos = p.base_pos + last_t;
    uint tile_k_lo = (p.sliding > 0u && first_qpos + 1u > p.sliding) ? (first_qpos + 1u - p.sliding) : 0u;
    uint tile_k_hi = p.base_pos + last_t + 1u;

    // 1) Preload 32 flattened (t, h_local) queries (pre-scaled by p.scale) into tg_q + per-row meta.
    if (tid < uint(BM)) {
        uint qf = tile_q0 + tid;
        bool valid = qf < total_q;
        uint tr = valid ? (qf / gqa) : 0u;
        uint hr = valid ? (kh * gqa + (qf % gqa)) : 0u;
        uint qp = p.base_pos + tr;
        tg_qpos[tid] = qp;
        tg_klo[tid] = (p.sliding > 0u && qp + 1u > p.sliding) ? (qp + 1u - p.sliding) : 0u;
        tg_m[tid] = (valid && (p.has_sink & 1u) != 0u) ? sinks[ulong(tr) * p.nq + hr] : -INFINITY;
        tg_l[tid] = (valid && (p.has_sink & 1u) != 0u) ? 1.0f : 0.0f;
        tg_alpha[tid] = 0.0f;
    }
    uint hd4 = hd >> 2;
    device const float4 *q4 = reinterpret_cast<device const float4 *>(q_buf);
    threadgroup half4 *tg_q4 = reinterpret_cast<threadgroup half4 *>(tg_q);
    uint total_q4 = uint(BM) * hd4;
    for (uint idx = tid; idx < total_q4; idx += 128u) {
        uint r = idx / hd4;
        uint d4 = idx % hd4;
        uint qf = tile_q0 + r;
        if (qf < total_q) {
            uint tr = qf / gqa;
            uint hr = kh * gqa + (qf % gqa);
            tg_q4[idx] = half4(q4[(ulong(tr) * p.nq + hr) * hd4 + d4] * p.scale);
        } else {
            tg_q4[idx] = half4(0.0h);
        }
    }
    if (p.d_rel > 0u && p.d_rel <= 16u) {
        for (uint idx = tid; idx < uint(BM) * p.d_rel; idx += 128u) {
            uint r = idx / p.d_rel;
            uint rd = idx % p.d_rel;
            uint qf = tile_q0 + r;
            if (qf < total_q) {
                uint tr = qf / gqa;
                uint hr = kh * gqa + (qf % gqa);
                tg_rq[r * 16u + rd] = half(rel_q[(ulong(tr) * p.nq + hr) * p.d_rel + rd]);
            } else {
                tg_rq[r * 16u + rd] = half(0.0h);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        BM, BK, BD, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        BM, BD, BK, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<NSG>> op_qk;
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<NSG>> op_pv;

    auto tQ0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        tg_q, dextents<int, 2>(BD, BM), array<int, 2>{1, int(hd)});
    auto tKV = tensor<threadgroup half, extents<int, BD, BK>, tensor_inline>(sh.kv, extents<int, BD, BK>());
    auto tP  = tensor<threadgroup half, extents<int, BK, BM>, tensor_inline>(tg_p, extents<int, BK, BM>());

    auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tKV), float>();
    auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    auto o1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    uchar o_row[32];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
            o0[i] = 0.0f;
            o1[i] = 0.0f;
            o_row[i] = uchar(o0.get_multidimensional_index(i)[1]);
        }
    }

    device const half4 *kh4 = reinterpret_cast<device const half4 *>(k_cache);
    device const half4 *vh4 = reinterpret_cast<device const half4 *>(v_cache);
    device const char4 *ki4 = reinterpret_cast<device const char4 *>(k_cache);
    device const char4 *vi4 = reinterpret_cast<device const char4 *>(v_cache);
    threadgroup half4 *kv_tg4 = reinterpret_cast<threadgroup half4 *>(sh.kv);
    bool pow2_cap = (p.sliding > 0u) && ((p.kv_cap & (p.kv_cap - 1u)) == 0u);
    uint cap_mask = p.kv_cap - 1u;
    bool rel_t = (p.has_sink & 4u) != 0u;
    device const float4 *rp4 = reinterpret_cast<device const float4 *>(rel_proj);
    threadgroup const half4 *tg_rq4 = reinterpret_cast<threadgroup const half4 *>(tg_rq);

    for (uint kb = tile_k_lo; kb < tile_k_hi; kb += uint(BK)) {
        uint n_k = min(uint(BK), tile_k_hi - kb);

        // 2) S = Q @ K^T via hardware Metal 4.1 NAX across d_chunks (1 or 2)
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            if (s_acc.is_valid_element(i)) s_acc[i] = 0.0f;
        }
        for (int dc = 0; dc < d_chunks; ++dc) {
            uint d4_off = uint(dc) * 16u;
            for (uint vi = tid; vi < 1024u; vi += 128u) {
                uint j = vi >> 4;
                uint c4 = vi & 15u;
                if (j < n_k) {
                    uint kp = kb + j;
                    uint slot = (p.sliding > 0u) ? (pow2_cap ? (kp & cap_mask) : (kp % p.kv_cap)) : kp;
                    ulong koff4 = (ulong(slot) * p.nk + kh) * hd4 + d4_off + c4;
                    if (p.kv_int8 == 0u) {
                        kv_tg4[vi] = kh4[koff4];
                    } else {
                        half ks = k_scales[ulong(slot) * p.nk + kh];
                        kv_tg4[vi] = half4(ki4[koff4]) * ks;
                    }
                } else {
                    kv_tg4[vi] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tQc = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
                tg_q + uint(dc) * 64u, dextents<int, 2>(BD, BM), array<int, 2>{1, int(hd)});
            op_qk.run(tQc, tKV, s_acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Stage the unique [d_lo..d_hi] rel_proj window into 3 KB SRAM overlapped with s_acc.store (0 extra barriers!)
        uint d_lo = (first_qpos >= kb + n_k - 1u) ? (first_qpos - (kb + n_k - 1u)) : 0u;
        bool has_rel_tile = (p.d_rel > 0u && p.d_rel <= 16u && d_lo < p.rel_extent && last_qpos >= kb);
        bool stage_rp = false;
        if (has_rel_tile && rel_t && p.d_rel == 16u) {
            uint d_hi = min(p.rel_extent - 1u, last_qpos - kb);
            uint n_dist = (d_lo <= d_hi) ? (d_hi - d_lo + 1u) : 0u;
            if (n_dist > 0u && n_dist <= 96u) {
                stage_rp = true;
                uint n_v4 = n_dist * 4u;
                for (uint idx = tid; idx < n_v4; idx += 128u) {
                    uint di = idx >> 2;
                    uint c4 = idx & 3u;
                    tg_rp[idx] = half4(rp4[ulong(d_lo + di) * 4ul + c4]);
                }
            }
        }
        auto tS = tensor<threadgroup float, extents<int, BK, BM>, tensor_inline>(sh.s, extents<int, BK, BM>());
        s_acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3) Causal + sliding mask + SRAM-staged banded relative bias + exact FP32 online softmax
        for (uint r = sg; r < uint(BM); r += 4u) {
            bool q_valid = (tile_q0 + r) < total_q;
            uint qpos = tg_qpos[r];
            uint klo = tg_klo[r];
            uint ka = kb + lane;
            uint kb2 = kb + lane + 32u;
            bool va = q_valid && (lane < n_k) && (ka >= klo) && (ka <= qpos);
            bool vb = q_valid && (lane + 32u < n_k) && (kb2 >= klo) && (kb2 <= qpos);
            float sa = va ? sh.s[r * 64u + lane] : -INFINITY;
            float sb = vb ? sh.s[r * 64u + lane + 32u] : -INFINITY;
            if (has_rel_tile) {
                if (stage_rp) {
                    half4 rq0 = tg_rq4[r * 4u + 0u];
                    half4 rq1 = tg_rq4[r * 4u + 1u];
                    half4 rq2 = tg_rq4[r * 4u + 2u];
                    half4 rq3 = tg_rq4[r * 4u + 3u];
                    if (va) {
                        uint dist = qpos - ka;
                        if (dist < p.rel_extent) {
                            uint d4 = (dist - d_lo) * 4u;
                            sa += float(dot(rq0, tg_rp[d4 + 0u]) + dot(rq1, tg_rp[d4 + 1u]))
                                + float(dot(rq2, tg_rp[d4 + 2u]) + dot(rq3, tg_rp[d4 + 3u]));
                        }
                    }
                    if (vb) {
                        uint dist = qpos - kb2;
                        if (dist < p.rel_extent) {
                            uint d4 = (dist - d_lo) * 4u;
                            sb += float(dot(rq0, tg_rp[d4 + 0u]) + dot(rq1, tg_rp[d4 + 1u]))
                                + float(dot(rq2, tg_rp[d4 + 2u]) + dot(rq3, tg_rp[d4 + 3u]));
                        }
                    }
                } else {
                    uint rb_base = r * 16u;
                    if (va) {
                        uint dist = qpos - ka;
                        if (dist < p.rel_extent) {
                            float rb = 0.0f;
                            for (uint rd = 0u; rd < p.d_rel; ++rd) {
                                float rpv = rel_t ? rel_proj[ulong(dist) * p.d_rel + rd]
                                                  : rel_proj[ulong(rd) * p.rel_extent + dist];
                                rb = fma(float(tg_rq[rb_base + rd]), rpv, rb);
                            }
                            sa += rb;
                        }
                    }
                    if (vb) {
                        uint dist = qpos - kb2;
                        if (dist < p.rel_extent) {
                            float rb = 0.0f;
                            for (uint rd = 0u; rd < p.d_rel; ++rd) {
                                float rpv = rel_t ? rel_proj[ulong(dist) * p.d_rel + rd]
                                                  : rel_proj[ulong(rd) * p.rel_extent + dist];
                                rb = fma(float(tg_rq[rb_base + rd]), rpv, rb);
                            }
                            sb += rb;
                        }
                    }
                }
            }
            float m_tile = simd_max(max(sa, sb));
            float m_old = tg_m[r];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            float pa = (va && isfinite(m_new)) ? exp(sa - m_new) : 0.0f;
            float pb = (vb && isfinite(m_new)) ? exp(sb - m_new) : 0.0f;
            float l_tile = simd_sum(pa + pb);
            tg_p[r * 64u + lane] = half(pa);
            tg_p[r * 64u + lane + 32u] = half(pb);
            if (lane == 0u) {
                tg_m[r] = m_new;
                tg_alpha[r] = alpha;
                tg_l[r] = tg_l[r] * alpha + l_tile;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4) Rescale O accumulators and run O += P @ V via hardware Metal 4.1 NAX
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                float al = tg_alpha[o_row[i]];
                o0[i] *= al;
                if (d_chunks > 1) o1[i] *= al;
            }
        }
        for (int dc = 0; dc < d_chunks; ++dc) {
            uint d4_off = uint(dc) * 16u;
            for (uint vi = tid; vi < 1024u; vi += 128u) {
                uint j = vi >> 4;
                uint c4 = vi & 15u;
                if (j < n_k) {
                    uint kp = kb + j;
                    uint slot = (p.sliding > 0u) ? (pow2_cap ? (kp & cap_mask) : (kp % p.kv_cap)) : kp;
                    ulong voff4 = (ulong(slot) * p.nk + kh) * hd4 + d4_off + c4;
                    if (p.kv_int8 == 0u) {
                        kv_tg4[vi] = vh4[voff4];
                    } else {
                        half vs = v_scales[ulong(slot) * p.nk + kh];
                        kv_tg4[vi] = half4(vi4[voff4]) * vs;
                    }
                } else {
                    kv_tg4[vi] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (dc == 0) op_pv.run(tP, tKV, o0);
            else         op_pv.run(tP, tKV, o1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 5) Normalize by tg_l, fuse optional sigmoid output gate, write coalesced float4 to out
    device float4 *out4 = reinterpret_cast<device float4 *>(out);
    device const float4 *gate4 = reinterpret_cast<device const float4 *>(gate);
    auto tOut = tensor<threadgroup float, extents<int, BD, BM>, tensor_inline>(sh.s, extents<int, BD, BM>());
    threadgroup float4 *out_tg4 = reinterpret_cast<threadgroup float4 *>(sh.s);
    for (int dc = 0; dc < d_chunks; ++dc) {
        if (dc == 0) o0.store(tOut);
        else         o1.store(tOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint d4_off = uint(dc) * 16u;
        for (uint vi = tid; vi < 512u; vi += 128u) {
            uint r = vi >> 4;
            uint c4 = vi & 15u;
            uint qf = tile_q0 + r;
            if (qf < total_q) {
                uint tr = qf / gqa;
                uint hr = kh * gqa + (qf % gqa);
                ulong ooff4 = (ulong(tr) * p.nq + hr) * hd4 + d4_off + c4;
                float inv_l = (tg_l[r] > 0.0f) ? (1.0f / tg_l[r]) : 0.0f;
                float4 res = out_tg4[vi] * inv_l;
                if (p.has_gate != 0u) {
                    float4 g = gate4[ooff4];
                    res /= (float4(1.0f) + exp(-g));
                }
                out4[ooff4] = res;
            }
        }
        if (dc + 1 < d_chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 2x-Rate FP16-Accumulator (relaxed_precision=true) Single-Pass BD=128 NAX FlashAttention!
// BM=32, BK=64, BD=128, NSG=4:
// - Overflow-proof normalized online softmax keeps |o_acc| <= max|V| at any context length -> full 2x half-acc NAX!
// - Direct device half tK/tV fast path for non-wrapping FP16 KV (ZERO sh.kv copy, ONLY 2 barriers/64-key block!)
// - Clean sh.kv fallback for INT8 KV and wrapping sliding chunks!
kernel void ops_attn_flash_nax_hd128(device const float *q_buf [[buffer(0)]],
                                     device const uchar *k_cache [[buffer(1)]],
                                     device const uchar *v_cache [[buffer(2)]],
                                     device const half *k_scales [[buffer(3)]],
                                     device const half *v_scales [[buffer(4)]],
                                     device const float *rel_q [[buffer(5)]],
                                     device const float *rel_proj [[buffer(6)]],
                                     device const float *sinks [[buffer(7)]],
                                     device const float *gate [[buffer(8)]],
                                     device float *out [[buffer(9)]],
                                     constant OpsAttnParams &p [[buffer(10)]],
                                     uint2 tgid [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 32, BK = 64, BD = 128, NSG = 4;
    constexpr float kLog2E = 1.4426950408889634f;
    uint kh = tgid.y;
    if (kh >= p.nk) return;
    uint gqa = p.nq / p.nk;
    uint total_q = p.count * gqa;
    uint tile_q0 = tgid.x * uint(BM);
    if (tile_q0 >= total_q) return;

    threadgroup half tg_q[BM * BD];       // 8 KB
    threadgroup union {
        half kv[BK * BD];                 // 16 KB (INT8/wrap K/V or 8 KB out_h epilogue)
        struct {
            half s[BM * BK];              // 4 KB (half s_acc!)
            half4 rp[96 * 4];             // 3 KB
        } sm;
    } sh;
    threadgroup half tg_p[BM * BK];       // 4 KB
    threadgroup half tg_rq[BM * 16];      // 1 KB
    threadgroup half tg_scale_o[BM];      // 64 B

    uint first_t = tile_q0 / gqa;
    uint last_q = min(tile_q0 + uint(BM - 1), total_q - 1u);
    uint last_t = last_q / gqa;
    uint first_qpos = p.base_pos + first_t;
    uint last_qpos = p.base_pos + last_t;
    uint tile_k_lo = (p.sliding > 0u && first_qpos + 1u > p.sliding) ? (first_qpos + 1u - p.sliding) : 0u;
    uint tile_k_hi = p.base_pos + last_t + 1u;

    float my_m[8], my_l[8];
    uint my_qpos[8], my_klo[8];
    bool my_valid[8];
    bool use_sink = (p.has_sink & 1u) != 0u;
    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 8u; ++ri) {
        uint r = sg + ri * 4u;
        uint qf = tile_q0 + r;
        bool valid = qf < total_q;
        my_valid[ri] = valid;
        uint tr = valid ? (qf / gqa) : 0u;
        uint hr = valid ? (kh * gqa + (qf % gqa)) : 0u;
        uint qp = p.base_pos + tr;
        my_qpos[ri] = qp;
        my_klo[ri] = (p.sliding > 0u && qp + 1u > p.sliding) ? (qp + 1u - p.sliding) : 0u;
        my_m[ri] = (valid && use_sink) ? (sinks[ulong(tr) * p.nq + hr] * kLog2E) : -INFINITY;
        my_l[ri] = (valid && use_sink) ? 1.0f : 0.0f;
    }
    device const float4 *q4 = reinterpret_cast<device const float4 *>(q_buf);
    threadgroup half4 *tg_q4 = reinterpret_cast<threadgroup half4 *>(tg_q);
    float q_scale = p.scale * kLog2E;
    for (uint idx = tid; idx < uint(BM * 32); idx += 128u) {
        uint r = idx >> 5;
        uint d4 = idx & 31u;
        uint qf = tile_q0 + r;
        if (qf < total_q) {
            uint tr = qf / gqa;
            uint hr = kh * gqa + (qf % gqa);
            tg_q4[idx] = half4(q4[(ulong(tr) * p.nq + hr) * 32ul + d4] * q_scale);
        } else {
            tg_q4[idx] = half4(0.0h);
        }
    }
    if (p.d_rel > 0u && p.d_rel <= 16u) {
        for (uint idx = tid; idx < uint(BM) * p.d_rel; idx += 128u) {
            uint r = idx / p.d_rel;
            uint rd = idx % p.d_rel;
            uint qf = tile_q0 + r;
            if (qf < total_q) {
                uint tr = qf / gqa;
                uint hr = kh * gqa + (qf % gqa);
                tg_rq[r * 16u + rd] = half(rel_q[(ulong(tr) * p.nq + hr) * p.d_rel + rd] * kLog2E);
            } else {
                tg_rq[r * 16u + rd] = half(0.0h);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        BM, BK, BD, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        BM, BD, BK, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<NSG>> op_qk;
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<NSG>> op_pv;

    auto tQ  = tensor<threadgroup half, extents<int, BD, BM>, tensor_inline>(tg_q, extents<int, BD, BM>());
    auto tKV = tensor<threadgroup half, extents<int, BD, BK>, tensor_inline>(sh.kv, extents<int, BD, BK>());
    auto tP  = tensor<threadgroup half, extents<int, BK, BM>, tensor_inline>(tg_p, extents<int, BK, BM>());
    auto tS  = tensor<threadgroup half, extents<int, BK, BM>, tensor_inline>(sh.sm.s, extents<int, BK, BM>());
    auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tKV), half>();
    auto o_acc = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
        if (o_acc.is_valid_element(i)) o_acc[i] = 0.0h;
    }

    device half *k_h_base = const_cast<device half *>(reinterpret_cast<device const half *>(k_cache)) + ulong(kh) * 128ul;
    device half *v_h_base = const_cast<device half *>(reinterpret_cast<device const half *>(v_cache)) + ulong(kh) * 128ul;
    int kv_row_stride = int(p.nk * 128u);
    device const half4 *kh4 = reinterpret_cast<device const half4 *>(k_cache);
    device const half4 *vh4 = reinterpret_cast<device const half4 *>(v_cache);
    device const char4 *ki4 = reinterpret_cast<device const char4 *>(k_cache);
    device const char4 *vi4 = reinterpret_cast<device const char4 *>(v_cache);
    threadgroup half4 *kv_tg4 = reinterpret_cast<threadgroup half4 *>(sh.kv);
    bool pow2_cap = (p.sliding > 0u) && ((p.kv_cap & (p.kv_cap - 1u)) == 0u);
    uint cap_mask = p.kv_cap - 1u;
    bool rel_t = (p.has_sink & 4u) != 0u;
    device const float4 *rp4 = reinterpret_cast<device const float4 *>(rel_proj);
    threadgroup const half4 *tg_rq4 = reinterpret_cast<threadgroup const half4 *>(tg_rq);

    for (uint kb = tile_k_lo; kb < tile_k_hi; kb += uint(BK)) {
        uint n_k = min(uint(BK), tile_k_hi - kb);
        uint slot0 = (p.sliding > 0u) ? (pow2_cap ? (kb & cap_mask) : (kb % p.kv_cap)) : kb;
        bool direct_fp16 = (p.kv_int8 == 0u) && (p.sliding == 0u || slot0 + n_k <= p.kv_cap);

        if (direct_fp16) {
            auto tKd = tensor<device half, dextents<int, 2>, tensor_inline>(
                k_h_base + ulong(slot0) * ulong(kv_row_stride), dextents<int, 2>(BD, int(n_k)), array<int, 2>{1, kv_row_stride});
            op_qk.run(tQ, tKd, s_acc);
        } else {
            for (uint vi = tid; vi < 2048u; vi += 128u) {
                uint j = vi >> 5;
                uint c4 = vi & 31u;
                if (j < n_k) {
                    uint kp = kb + j;
                    uint slot = (p.sliding > 0u) ? (pow2_cap ? (kp & cap_mask) : (kp % p.kv_cap)) : kp;
                    ulong koff4 = (ulong(slot) * p.nk + kh) * 32ul + c4;
                    if (p.kv_int8 == 0u) kv_tg4[vi] = kh4[koff4];
                    else                 kv_tg4[vi] = half4(ki4[koff4]) * k_scales[ulong(slot) * p.nk + kh];
                } else {
                    kv_tg4[vi] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk.run(tQ, tKV, s_acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint d_lo = (first_qpos >= kb + n_k - 1u) ? (first_qpos - (kb + n_k - 1u)) : 0u;
        bool has_rel_tile = (p.d_rel > 0u && p.d_rel <= 16u && d_lo < p.rel_extent && last_qpos >= kb);
        bool stage_rp = false;
        if (has_rel_tile && rel_t && p.d_rel == 16u) {
            uint d_hi = min(p.rel_extent - 1u, last_qpos - kb);
            uint n_dist = (d_lo <= d_hi) ? (d_hi - d_lo + 1u) : 0u;
            if (n_dist > 0u && n_dist <= 96u) {
                stage_rp = true;
                uint n_v4 = n_dist * 4u;
                for (uint idx = tid; idx < n_v4; idx += 128u) {
                    uint di = idx >> 2;
                    uint c4 = idx & 3u;
                    sh.sm.rp[idx] = half4(rp4[ulong(d_lo + di) * 4ul + c4]);
                }
            }
        }
        s_acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Overflow-proof normalized online softmax: o_acc stays bounded by max|V| forever!
        uint ka = kb + lane;
        uint kb2 = kb + lane + 32u;
        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 8u; ++ri) {
            uint r = sg + ri * 4u;
            uint qpos = my_qpos[ri];
            uint klo = my_klo[ri];
            bool va = my_valid[ri] && (lane < n_k) && (ka >= klo) && (ka <= qpos);
            bool vb = my_valid[ri] && (lane + 32u < n_k) && (kb2 >= klo) && (kb2 <= qpos);
            float sa = va ? float(sh.sm.s[r * 64u + lane]) : -INFINITY;
            float sb = vb ? float(sh.sm.s[r * 64u + lane + 32u]) : -INFINITY;
            if (has_rel_tile) {
                if (stage_rp) {
                    half4 rq0 = tg_rq4[r * 4u + 0u], rq1 = tg_rq4[r * 4u + 1u];
                    half4 rq2 = tg_rq4[r * 4u + 2u], rq3 = tg_rq4[r * 4u + 3u];
                    if (va) {
                        uint dist = qpos - ka;
                        if (dist < p.rel_extent) {
                            uint d4 = (dist - d_lo) * 4u;
                            sa += float(dot(rq0, sh.sm.rp[d4 + 0u]) + dot(rq1, sh.sm.rp[d4 + 1u]))
                                + float(dot(rq2, sh.sm.rp[d4 + 2u]) + dot(rq3, sh.sm.rp[d4 + 3u]));
                        }
                    }
                    if (vb) {
                        uint dist = qpos - kb2;
                        if (dist < p.rel_extent) {
                            uint d4 = (dist - d_lo) * 4u;
                            sb += float(dot(rq0, sh.sm.rp[d4 + 0u]) + dot(rq1, sh.sm.rp[d4 + 1u]))
                                + float(dot(rq2, sh.sm.rp[d4 + 2u]) + dot(rq3, sh.sm.rp[d4 + 3u]));
                        }
                    }
                } else {
                    uint rb_base = r * 16u;
                    if (va) {
                        uint dist = qpos - ka;
                        if (dist < p.rel_extent) {
                            float rb = 0.0f;
                            for (uint rd = 0u; rd < p.d_rel; ++rd) {
                                float rpv = rel_t ? rel_proj[ulong(dist) * p.d_rel + rd] : rel_proj[ulong(rd) * p.rel_extent + dist];
                                rb = fma(float(tg_rq[rb_base + rd]), rpv, rb);
                            }
                            sa += rb;
                        }
                    }
                    if (vb) {
                        uint dist = qpos - kb2;
                        if (dist < p.rel_extent) {
                            float rb = 0.0f;
                            for (uint rd = 0u; rd < p.d_rel; ++rd) {
                                float rpv = rel_t ? rel_proj[ulong(dist) * p.d_rel + rd] : rel_proj[ulong(rd) * p.rel_extent + dist];
                                rb = fma(float(tg_rq[rb_base + rd]), rpv, rb);
                            }
                            sb += rb;
                        }
                    }
                }
            }
            float m_tile = simd_max(max(sa, sb));
            float m_old = my_m[ri];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
            float pa = (va && isfinite(m_new)) ? exp2(sa - m_new) : 0.0f;
            float pb = (vb && isfinite(m_new)) ? exp2(sb - m_new) : 0.0f;
            float l_tile = simd_sum(pa + pb);
            float l_old_s = my_l[ri] * alpha;
            float l_new = l_old_s + l_tile;
            float inv_ln = (l_new > 0.0f) ? (1.0f / l_new) : 0.0f;
            tg_p[r * 64u + lane] = half(pa * inv_ln);
            tg_p[r * 64u + lane + 32u] = half(pb * inv_ln);
            my_m[ri] = m_new;
            my_l[ri] = l_new;
            if (lane == 0u) tg_scale_o[r] = half(l_old_s * inv_ln);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
            if (o_acc.is_valid_element(i)) o_acc[i] *= tg_scale_o[o_acc.get_multidimensional_index(i)[1]];
        }
        if (direct_fp16) {
            auto tVd = tensor<device half, dextents<int, 2>, tensor_inline>(
                v_h_base + ulong(slot0) * ulong(kv_row_stride), dextents<int, 2>(BD, int(n_k)), array<int, 2>{1, kv_row_stride});
            op_pv.run(tP, tVd, o_acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (uint vi = tid; vi < 2048u; vi += 128u) {
                uint j = vi >> 5;
                uint c4 = vi & 31u;
                if (j < n_k) {
                    uint kp = kb + j;
                    uint slot = (p.sliding > 0u) ? (pow2_cap ? (kp & cap_mask) : (kp % p.kv_cap)) : kp;
                    ulong voff4 = (ulong(slot) * p.nk + kh) * 32ul + c4;
                    if (p.kv_int8 == 0u) kv_tg4[vi] = vh4[voff4];
                    else                 kv_tg4[vi] = half4(vi4[voff4]) * v_scales[ulong(slot) * p.nk + kh];
                } else {
                    kv_tg4[vi] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_pv.run(tP, tKV, o_acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // o_acc is ALREADY normalized! Store half[32x128] (8 KB) into sh.kv, fuse optional sigmoid gate, write float4!
    device float4 *out4 = reinterpret_cast<device float4 *>(out);
    device const float4 *gate4 = reinterpret_cast<device const float4 *>(gate);
    auto tOut = tensor<threadgroup half, extents<int, BD, BM>, tensor_inline>(sh.kv, extents<int, BD, BM>());
    o_acc.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const half4 *out_tg4 = reinterpret_cast<threadgroup const half4 *>(sh.kv);
    for (uint vi = tid; vi < 1024u; vi += 128u) {
        uint r = vi >> 5;
        uint c4 = vi & 31u;
        uint qf = tile_q0 + r;
        if (qf < total_q) {
            uint tr = qf / gqa;
            uint hr = kh * gqa + (qf % gqa);
            ulong ooff4 = (ulong(tr) * p.nq + hr) * 32ul + c4;
            float4 res = float4(out_tg4[vi]);
            if (p.has_gate != 0u) {
                float4 g = gate4[ooff4];
                res /= (float4(1.0f) + exp(-g));
            }
            out4[ooff4] = res;
        }
    }
}

// 15.56 KB SRAM (2 TGs/core!) Zero-sh.kv Direct-FP16 2x-Rate NAX FlashAttention (BM=32, BK=64, BD=128, NSG=4)!
// Eliminates the 16 KB sh.kv union completely via non-wrapping `n_k = min(n_k, kv_cap - slot0)` stepping,
// in-place `tg_sp[32x64]` (S -> P), and `tg_q[32x128]` epilogue reuse -> 2x GPU occupancy on M5 Max!
kernel void ops_attn_flash_nax_hd128_fp16(device const float *q_buf [[buffer(0)]],
                                          device const uchar *k_cache [[buffer(1)]],
                                          device const uchar *v_cache [[buffer(2)]],
                                          device const half *k_scales [[buffer(3)]],
                                          device const half *v_scales [[buffer(4)]],
                                          device const float *rel_q [[buffer(5)]],
                                          device const float *rel_proj [[buffer(6)]],
                                          device const float *sinks [[buffer(7)]],
                                          device const float *gate [[buffer(8)]],
                                          device float *out [[buffer(9)]],
                                          constant OpsAttnParams &p [[buffer(10)]],
                                          uint2 tgid [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)k_scales; (void)v_scales;
    constexpr int BM = 32, BK = 64, BD = 128, NSG = 4;
    constexpr float kLog2E = 1.4426950408889634f;
    uint kh = tgid.y;
    if (kh >= p.nk) return;
    uint gqa = p.nq / p.nk;
    uint total_q = p.count * gqa;
    uint tile_q0 = tgid.x * uint(BM);
    if (tile_q0 >= total_q) return;

    threadgroup half tg_q[BM * BD];       // 8,192 B (reused as tOut epilogue!)
    threadgroup half tg_sp[BM * BK];      // 4,096 B (in-place S -> P!)
    threadgroup half4 tg_rp[80 * 4];      // 2,560 B (covers up to 80 rel distances)
    threadgroup half tg_rq[BM * 16];      // 1,024 B
    threadgroup half tg_scale_o[BM];      //    64 B -> 15,936 B total <= 16 KB (2 TGs/core!)

    uint first_t = tile_q0 / gqa;
    uint last_q = min(tile_q0 + uint(BM - 1), total_q - 1u);
    uint last_t = last_q / gqa;
    uint first_qpos = p.base_pos + first_t;
    uint last_qpos = p.base_pos + last_t;
    uint tile_k_lo = (p.sliding > 0u && first_qpos + 1u > p.sliding) ? (first_qpos + 1u - p.sliding) : 0u;
    uint tile_k_hi = p.base_pos + last_t + 1u;

    float my_m[8], my_l[8];
    uint my_qpos[8], my_klo[8];
    bool my_valid[8];
    bool use_sink = (p.has_sink & 1u) != 0u;
    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 8u; ++ri) {
        uint r = sg + ri * 4u;
        uint qf = tile_q0 + r;
        bool valid = qf < total_q;
        my_valid[ri] = valid;
        uint tr = valid ? (qf / gqa) : 0u;
        uint hr = valid ? (kh * gqa + (qf % gqa)) : 0u;
        uint qp = p.base_pos + tr;
        my_qpos[ri] = qp;
        my_klo[ri] = (p.sliding > 0u && qp + 1u > p.sliding) ? (qp + 1u - p.sliding) : 0u;
        my_m[ri] = (valid && use_sink) ? (sinks[ulong(tr) * p.nq + hr] * kLog2E) : -INFINITY;
        my_l[ri] = (valid && use_sink) ? 1.0f : 0.0f;
    }
    device const float4 *q4 = reinterpret_cast<device const float4 *>(q_buf);
    threadgroup half4 *tg_q4 = reinterpret_cast<threadgroup half4 *>(tg_q);
    float q_scale = p.scale * kLog2E;
    for (uint idx = tid; idx < uint(BM * 32); idx += 128u) {
        uint r = idx >> 5;
        uint d4 = idx & 31u;
        uint qf = tile_q0 + r;
        if (qf < total_q) {
            uint tr = qf / gqa;
            uint hr = kh * gqa + (qf % gqa);
            tg_q4[idx] = half4(q4[(ulong(tr) * p.nq + hr) * 32ul + d4] * q_scale);
        } else {
            tg_q4[idx] = half4(0.0h);
        }
    }
    if (p.d_rel > 0u && p.d_rel <= 16u) {
        for (uint idx = tid; idx < uint(BM) * p.d_rel; idx += 128u) {
            uint r = idx / p.d_rel;
            uint rd = idx % p.d_rel;
            uint qf = tile_q0 + r;
            if (qf < total_q) {
                uint tr = qf / gqa;
                uint hr = kh * gqa + (qf % gqa);
                tg_rq[r * 16u + rd] = half(rel_q[(ulong(tr) * p.nq + hr) * p.d_rel + rd] * kLog2E);
            } else {
                tg_rq[r * 16u + rd] = half(0.0h);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        BM, BK, BD, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        BM, BD, BK, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<NSG>> op_qk;
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<NSG>> op_pv;

    device half *k_h_base = const_cast<device half *>(reinterpret_cast<device const half *>(k_cache)) + ulong(kh) * 128ul;
    device half *v_h_base = const_cast<device half *>(reinterpret_cast<device const half *>(v_cache)) + ulong(kh) * 128ul;
    int kv_row_stride = int(p.nk * 128u);
    auto tQ  = tensor<threadgroup half, extents<int, BD, BM>, tensor_inline>(tg_q, extents<int, BD, BM>());
    auto tSP = tensor<threadgroup half, extents<int, BK, BM>, tensor_inline>(tg_sp, extents<int, BK, BM>());
    auto tKd0 = tensor<device half, dextents<int, 2>, tensor_inline>(k_h_base, dextents<int, 2>(BD, BK), array<int, 2>{1, kv_row_stride});
    auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tKd0), half>();
    auto o_acc = op_pv.template get_destination_cooperative_tensor<decltype(tSP), decltype(tKd0), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
        if (o_acc.is_valid_element(i)) o_acc[i] = 0.0h;
    }

    bool pow2_cap = (p.sliding > 0u) && ((p.kv_cap & (p.kv_cap - 1u)) == 0u);
    uint cap_mask = p.kv_cap - 1u;
    bool rel_t = (p.has_sink & 4u) != 0u;
    device const float4 *rp4 = reinterpret_cast<device const float4 *>(rel_proj);
    threadgroup const half4 *tg_rq4 = reinterpret_cast<threadgroup const half4 *>(tg_rq);

    for (uint kb = tile_k_lo; kb < tile_k_hi; ) {
        uint slot0 = (p.sliding > 0u) ? (pow2_cap ? (kb & cap_mask) : (kb % p.kv_cap)) : kb;
        uint n_k = min(uint(BK), tile_k_hi - kb);
        if (p.sliding > 0u) n_k = min(n_k, p.kv_cap - slot0);

        auto tKd = tensor<device half, dextents<int, 2>, tensor_inline>(
            k_h_base + ulong(slot0) * ulong(kv_row_stride), dextents<int, 2>(BD, int(n_k)), array<int, 2>{1, kv_row_stride});
        op_qk.run(tQ, tKd, s_acc);

        uint d_lo = (first_qpos >= kb + n_k - 1u) ? (first_qpos - (kb + n_k - 1u)) : 0u;
        bool has_rel_tile = (p.d_rel > 0u && p.d_rel <= 16u && d_lo < p.rel_extent && last_qpos >= kb);
        bool stage_rp = false;
        if (has_rel_tile && rel_t && p.d_rel == 16u) {
            uint d_hi = min(p.rel_extent - 1u, last_qpos - kb);
            uint n_dist = (d_lo <= d_hi) ? (d_hi - d_lo + 1u) : 0u;
            if (n_dist > 0u && n_dist <= 80u) {
                stage_rp = true;
                uint n_v4 = n_dist * 4u;
                for (uint idx = tid; idx < n_v4; idx += 128u) {
                    uint di = idx >> 2;
                    uint c4 = idx & 3u;
                    tg_rp[idx] = half4(rp4[ulong(d_lo + di) * 4ul + c4]);
                }
            }
        }
        s_acc.store(tSP);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint ka = kb + lane;
        uint kb2 = kb + lane + 32u;
        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 8u; ++ri) {
            uint r = sg + ri * 4u;
            uint qpos = my_qpos[ri];
            uint klo = my_klo[ri];
            bool va = my_valid[ri] && (lane < n_k) && (ka >= klo) && (ka <= qpos);
            bool vb = my_valid[ri] && (lane + 32u < n_k) && (kb2 >= klo) && (kb2 <= qpos);
            float sa = va ? float(tg_sp[r * 64u + lane]) : -INFINITY;
            float sb = vb ? float(tg_sp[r * 64u + lane + 32u]) : -INFINITY;
            if (has_rel_tile) {
                if (stage_rp) {
                    half4 rq0 = tg_rq4[r * 4u + 0u], rq1 = tg_rq4[r * 4u + 1u];
                    half4 rq2 = tg_rq4[r * 4u + 2u], rq3 = tg_rq4[r * 4u + 3u];
                    if (va) {
                        uint dist = qpos - ka;
                        if (dist < p.rel_extent) {
                            uint d4 = (dist - d_lo) * 4u;
                            sa += float(dot(rq0, tg_rp[d4 + 0u]) + dot(rq1, tg_rp[d4 + 1u]))
                                + float(dot(rq2, tg_rp[d4 + 2u]) + dot(rq3, tg_rp[d4 + 3u]));
                        }
                    }
                    if (vb) {
                        uint dist = qpos - kb2;
                        if (dist < p.rel_extent) {
                            uint d4 = (dist - d_lo) * 4u;
                            sb += float(dot(rq0, tg_rp[d4 + 0u]) + dot(rq1, tg_rp[d4 + 1u]))
                                + float(dot(rq2, tg_rp[d4 + 2u]) + dot(rq3, tg_rp[d4 + 3u]));
                        }
                    }
                } else {
                    uint rb_base = r * 16u;
                    if (va) {
                        uint dist = qpos - ka;
                        if (dist < p.rel_extent) {
                            float rb = 0.0f;
                            for (uint rd = 0u; rd < p.d_rel; ++rd) {
                                float rpv = rel_t ? rel_proj[ulong(dist) * p.d_rel + rd] : rel_proj[ulong(rd) * p.rel_extent + dist];
                                rb = fma(float(tg_rq[rb_base + rd]), rpv, rb);
                            }
                            sa += rb;
                        }
                    }
                    if (vb) {
                        uint dist = qpos - kb2;
                        if (dist < p.rel_extent) {
                            float rb = 0.0f;
                            for (uint rd = 0u; rd < p.d_rel; ++rd) {
                                float rpv = rel_t ? rel_proj[ulong(dist) * p.d_rel + rd] : rel_proj[ulong(rd) * p.rel_extent + dist];
                                rb = fma(float(tg_rq[rb_base + rd]), rpv, rb);
                            }
                            sb += rb;
                        }
                    }
                }
            }
            float m_tile = simd_max(max(sa, sb));
            float m_old = my_m[ri];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
            float pa = (va && isfinite(m_new)) ? exp2(sa - m_new) : 0.0f;
            float pb = (vb && isfinite(m_new)) ? exp2(sb - m_new) : 0.0f;
            float l_tile = simd_sum(pa + pb);
            float l_old_s = my_l[ri] * alpha;
            float l_new = l_old_s + l_tile;
            float inv_ln = (l_new > 0.0f) ? (1.0f / l_new) : 0.0f;
            tg_sp[r * 64u + lane] = half(pa * inv_ln);
            tg_sp[r * 64u + lane + 32u] = half(pb * inv_ln);
            my_m[ri] = m_new;
            my_l[ri] = l_new;
            if (lane == 0u) tg_scale_o[r] = half(l_old_s * inv_ln);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
            if (o_acc.is_valid_element(i)) o_acc[i] *= tg_scale_o[o_acc.get_multidimensional_index(i)[1]];
        }
        auto tVd = tensor<device half, dextents<int, 2>, tensor_inline>(
            v_h_base + ulong(slot0) * ulong(kv_row_stride), dextents<int, 2>(BD, int(n_k)), array<int, 2>{1, kv_row_stride});
        op_pv.run(tSP, tVd, o_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        kb += n_k;
    }

    // Reuse tg_q (dead after K-loop!) as 8 KB half[32x128] epilogue buffer!
    device float4 *out4 = reinterpret_cast<device float4 *>(out);
    device const float4 *gate4 = reinterpret_cast<device const float4 *>(gate);
    auto tOut = tensor<threadgroup half, extents<int, BD, BM>, tensor_inline>(tg_q, extents<int, BD, BM>());
    o_acc.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const half4 *out_tg4 = reinterpret_cast<threadgroup const half4 *>(tg_q);
    for (uint vi = tid; vi < 1024u; vi += 128u) {
        uint r = vi >> 5;
        uint c4 = vi & 31u;
        uint qf = tile_q0 + r;
        if (qf < total_q) {
            uint tr = qf / gqa;
            uint hr = kh * gqa + (qf % gqa);
            ulong ooff4 = (ulong(tr) * p.nq + hr) * 32ul + c4;
            float4 res = float4(out_tg4[vi]);
            if (p.has_gate != 0u) {
                float4 g = gate4[ooff4];
                res /= (float4(1.0f) + exp(-g));
            }
            out4[ooff4] = res;
        }
    }
}

// 16.0 KB SRAM (2 TGs/core!) Zero-sh.kv Direct-INT8 W8A16 NAX FlashAttention (BM=32, BK=64, BD=128, NSG=4)!
// Reads INT8 KV directly from device memory via Metal 4.1 W8A16 matmul2d (HALF the DRAM traffic of FP16,
// ZERO sh.kv dequant loop, ONLY 2 barriers/64 keys, full FP32 s_acc/o_acc accumulators)!
kernel void ops_attn_flash_nax_hd128_int8(device const float *q_buf [[buffer(0)]],
                                          device const uchar *k_cache [[buffer(1)]],
                                          device const uchar *v_cache [[buffer(2)]],
                                          device const half *k_scales [[buffer(3)]],
                                          device const half *v_scales [[buffer(4)]],
                                          device const float *rel_q [[buffer(5)]],
                                          device const float *rel_proj [[buffer(6)]],
                                          device const float *sinks [[buffer(7)]],
                                          device const float *gate [[buffer(8)]],
                                          device float *out [[buffer(9)]],
                                          constant OpsAttnParams &p [[buffer(10)]],
                                          uint2 tgid [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 32, BK = 64, BD = 128, NSG = 4;
    constexpr float kLog2E = 1.4426950408889634f;
    uint kh = tgid.y;
    if (kh >= p.nk) return;
    uint gqa = p.nq / p.nk;
    uint total_q = p.count * gqa;
    uint tile_q0 = tgid.x * uint(BM);
    if (tile_q0 >= total_q) return;

    threadgroup half tg_q[BM * BD];       // 8,192 B
    threadgroup half tg_sp[BM * BK];      // 4,096 B (in-place S -> P * v_scale!)
    threadgroup half4 tg_rp[80 * 4];      // 2,560 B
    threadgroup half tg_rq[BM * 16];      // 1,024 B
    threadgroup float tg_scale_o[BM];     //   128 B -> 16,000 B <= 16 KB (2 TGs/core!)

    uint first_t = tile_q0 / gqa;
    uint last_q = min(tile_q0 + uint(BM - 1), total_q - 1u);
    uint last_t = last_q / gqa;
    uint first_qpos = p.base_pos + first_t;
    uint last_qpos = p.base_pos + last_t;
    uint tile_k_lo = (p.sliding > 0u && first_qpos + 1u > p.sliding) ? (first_qpos + 1u - p.sliding) : 0u;
    uint tile_k_hi = p.base_pos + last_t + 1u;

    float my_m[8], my_l[8];
    uint my_qpos[8], my_klo[8];
    bool my_valid[8];
    bool use_sink = (p.has_sink & 1u) != 0u;
    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 8u; ++ri) {
        uint r = sg + ri * 4u;
        uint qf = tile_q0 + r;
        bool valid = qf < total_q;
        my_valid[ri] = valid;
        uint tr = valid ? (qf / gqa) : 0u;
        uint hr = valid ? (kh * gqa + (qf % gqa)) : 0u;
        uint qp = p.base_pos + tr;
        my_qpos[ri] = qp;
        my_klo[ri] = (p.sliding > 0u && qp + 1u > p.sliding) ? (qp + 1u - p.sliding) : 0u;
        my_m[ri] = (valid && use_sink) ? (sinks[ulong(tr) * p.nq + hr] * kLog2E) : -INFINITY;
        my_l[ri] = (valid && use_sink) ? 1.0f : 0.0f;
    }
    device const float4 *q4 = reinterpret_cast<device const float4 *>(q_buf);
    threadgroup half4 *tg_q4 = reinterpret_cast<threadgroup half4 *>(tg_q);
    float q_scale = p.scale * kLog2E;
    for (uint idx = tid; idx < uint(BM * 32); idx += 128u) {
        uint r = idx >> 5;
        uint d4 = idx & 31u;
        uint qf = tile_q0 + r;
        if (qf < total_q) {
            uint tr = qf / gqa;
            uint hr = kh * gqa + (qf % gqa);
            tg_q4[idx] = half4(q4[(ulong(tr) * p.nq + hr) * 32ul + d4] * q_scale);
        } else {
            tg_q4[idx] = half4(0.0h);
        }
    }
    if (p.d_rel > 0u && p.d_rel <= 16u) {
        for (uint idx = tid; idx < uint(BM) * p.d_rel; idx += 128u) {
            uint r = idx / p.d_rel;
            uint rd = idx % p.d_rel;
            uint qf = tile_q0 + r;
            if (qf < total_q) {
                uint tr = qf / gqa;
                uint hr = kh * gqa + (qf % gqa);
                tg_rq[r * 16u + rd] = half(rel_q[(ulong(tr) * p.nq + hr) * p.d_rel + rd] * kLog2E);
            } else {
                tg_rq[r * 16u + rd] = half(0.0h);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        BM, BK, BD, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        BM, BD, BK, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<NSG>> op_qk;
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<NSG>> op_pv;

    device int8_t *k_i8_base = const_cast<device int8_t *>(reinterpret_cast<device const int8_t *>(k_cache)) + ulong(kh) * 128ul;
    device int8_t *v_i8_base = const_cast<device int8_t *>(reinterpret_cast<device const int8_t *>(v_cache)) + ulong(kh) * 128ul;
    int kv_row_stride = int(p.nk * 128u);
    auto tQ  = tensor<threadgroup half, extents<int, BD, BM>, tensor_inline>(tg_q, extents<int, BD, BM>());
    auto tSP = tensor<threadgroup half, extents<int, BK, BM>, tensor_inline>(tg_sp, extents<int, BK, BM>());
    auto tKd0 = tensor<device int8_t, dextents<int, 2>, tensor_inline>(k_i8_base, dextents<int, 2>(BD, BK), array<int, 2>{1, kv_row_stride});
    auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tKd0), float>();
    auto o_acc = op_pv.template get_destination_cooperative_tensor<decltype(tSP), decltype(tKd0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
        if (o_acc.is_valid_element(i)) o_acc[i] = 0.0f;
    }

    bool pow2_cap = (p.sliding > 0u) && ((p.kv_cap & (p.kv_cap - 1u)) == 0u);
    uint cap_mask = p.kv_cap - 1u;
    bool rel_t = (p.has_sink & 4u) != 0u;
    device const float4 *rp4 = reinterpret_cast<device const float4 *>(rel_proj);
    threadgroup const half4 *tg_rq4 = reinterpret_cast<threadgroup const half4 *>(tg_rq);

    for (uint kb = tile_k_lo; kb < tile_k_hi; ) {
        uint slot0 = (p.sliding > 0u) ? (pow2_cap ? (kb & cap_mask) : (kb % p.kv_cap)) : kb;
        uint n_k = min(uint(BK), tile_k_hi - kb);
        if (p.sliding > 0u) n_k = min(n_k, p.kv_cap - slot0);

        auto tKd = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
            k_i8_base + ulong(slot0) * ulong(kv_row_stride), dextents<int, 2>(BD, int(n_k)), array<int, 2>{1, kv_row_stride});
        op_qk.run(tQ, tKd, s_acc);

        uint d_lo = (first_qpos >= kb + n_k - 1u) ? (first_qpos - (kb + n_k - 1u)) : 0u;
        bool has_rel_tile = (p.d_rel > 0u && p.d_rel <= 16u && d_lo < p.rel_extent && last_qpos >= kb);
        bool stage_rp = false;
        if (has_rel_tile && rel_t && p.d_rel == 16u) {
            uint d_hi = min(p.rel_extent - 1u, last_qpos - kb);
            uint n_dist = (d_lo <= d_hi) ? (d_hi - d_lo + 1u) : 0u;
            if (n_dist > 0u && n_dist <= 80u) {
                stage_rp = true;
                uint n_v4 = n_dist * 4u;
                for (uint idx = tid; idx < n_v4; idx += 128u) {
                    uint di = idx >> 2;
                    uint c4 = idx & 3u;
                    tg_rp[idx] = half4(rp4[ulong(d_lo + di) * 4ul + c4]);
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            if (s_acc.is_valid_element(i)) {
                auto coord = s_acc.get_multidimensional_index(i);
                uint col = uint(coord[0]);
                float ks = (col < n_k) ? float(k_scales[ulong(slot0 + col) * p.nk + kh]) : 0.0f;
                tg_sp[uint(coord[1]) * 64u + col] = half(s_acc[i] * ks);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint ka = kb + lane;
        uint kb2 = kb + lane + 32u;
        float vs_a = (lane < n_k) ? (float(v_scales[ulong(slot0 + lane) * p.nk + kh]) * 128.0f) : 0.0f;
        float vs_b = (lane + 32u < n_k) ? (float(v_scales[ulong(slot0 + lane + 32u) * p.nk + kh]) * 128.0f) : 0.0f;
        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 8u; ++ri) {
            uint r = sg + ri * 4u;
            uint qpos = my_qpos[ri];
            uint klo = my_klo[ri];
            bool va = my_valid[ri] && (lane < n_k) && (ka >= klo) && (ka <= qpos);
            bool vb = my_valid[ri] && (lane + 32u < n_k) && (kb2 >= klo) && (kb2 <= qpos);
            float sa = va ? float(tg_sp[r * 64u + lane]) : -INFINITY;
            float sb = vb ? float(tg_sp[r * 64u + lane + 32u]) : -INFINITY;
            if (has_rel_tile) {
                if (stage_rp) {
                    half4 rq0 = tg_rq4[r * 4u + 0u], rq1 = tg_rq4[r * 4u + 1u];
                    half4 rq2 = tg_rq4[r * 4u + 2u], rq3 = tg_rq4[r * 4u + 3u];
                    if (va) {
                        uint dist = qpos - ka;
                        if (dist < p.rel_extent) {
                            uint d4 = (dist - d_lo) * 4u;
                            sa += float(dot(rq0, tg_rp[d4 + 0u]) + dot(rq1, tg_rp[d4 + 1u]))
                                + float(dot(rq2, tg_rp[d4 + 2u]) + dot(rq3, tg_rp[d4 + 3u]));
                        }
                    }
                    if (vb) {
                        uint dist = qpos - kb2;
                        if (dist < p.rel_extent) {
                            uint d4 = (dist - d_lo) * 4u;
                            sb += float(dot(rq0, tg_rp[d4 + 0u]) + dot(rq1, tg_rp[d4 + 1u]))
                                + float(dot(rq2, tg_rp[d4 + 2u]) + dot(rq3, tg_rp[d4 + 3u]));
                        }
                    }
                } else {
                    uint rb_base = r * 16u;
                    if (va) {
                        uint dist = qpos - ka;
                        if (dist < p.rel_extent) {
                            float rb = 0.0f;
                            for (uint rd = 0u; rd < p.d_rel; ++rd) {
                                float rpv = rel_t ? rel_proj[ulong(dist) * p.d_rel + rd] : rel_proj[ulong(rd) * p.rel_extent + dist];
                                rb = fma(float(tg_rq[rb_base + rd]), rpv, rb);
                            }
                            sa += rb;
                        }
                    }
                    if (vb) {
                        uint dist = qpos - kb2;
                        if (dist < p.rel_extent) {
                            float rb = 0.0f;
                            for (uint rd = 0u; rd < p.d_rel; ++rd) {
                                float rpv = rel_t ? rel_proj[ulong(dist) * p.d_rel + rd] : rel_proj[ulong(rd) * p.rel_extent + dist];
                                rb = fma(float(tg_rq[rb_base + rd]), rpv, rb);
                            }
                            sb += rb;
                        }
                    }
                }
            }
            float m_tile = simd_max(max(sa, sb));
            float m_old = my_m[ri];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
            float pa = (va && isfinite(m_new)) ? exp2(sa - m_new) : 0.0f;
            float pb = (vb && isfinite(m_new)) ? exp2(sb - m_new) : 0.0f;
            float l_tile = simd_sum(pa + pb);
            float l_old_s = my_l[ri] * alpha;
            float l_new = l_old_s + l_tile;
            float inv_ln = (l_new > 0.0f) ? (1.0f / l_new) : 0.0f;
            tg_sp[r * 64u + lane] = half(pa * inv_ln * vs_a);
            tg_sp[r * 64u + lane + 32u] = half(pb * inv_ln * vs_b);
            my_m[ri] = m_new;
            my_l[ri] = l_new;
            if (lane == 0u) tg_scale_o[r] = l_old_s * inv_ln;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
            if (o_acc.is_valid_element(i)) o_acc[i] *= tg_scale_o[o_acc.get_multidimensional_index(i)[1]];
        }
        auto tVd = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
            v_i8_base + ulong(slot0) * ulong(kv_row_stride), dextents<int, 2>(BD, int(n_k)), array<int, 2>{1, kv_row_stride});
        op_pv.run(tSP, tVd, o_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        kb += n_k;
    }

    // Direct FP32 register epilogue (zero epilogue barrier, full FP32 precision!)
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
        if (o_acc.is_valid_element(i)) {
            auto coord = o_acc.get_multidimensional_index(i);
            uint d = uint(coord[0]);
            uint r = uint(coord[1]);
            uint qf = tile_q0 + r;
            if (qf < total_q) {
                uint tr = qf / gqa;
                uint hr = kh * gqa + (qf % gqa);
                ulong ooff = (ulong(tr) * p.nq + hr) * 128ul + d;
                float res = o_acc[i] * (1.0f / 128.0f);
                if (p.has_gate != 0u) res /= (1.0f + exp(-gate[ooff]));
                out[ooff] = res;
            }
        }
    }
}

// 16.2 KB SRAM (2 TGs/core!) Bit-Exact Deterministic Split-K Metal 4.1 NAX Attention (BM=32, BK=64, BD=128, NSG=4)!
// Supports BOTH FP16 KV (direct device half) and INT8 KV (direct device int8_t W8A16) with ZERO sh.kv!
// Mathematically 0.000e0 bit-exact between count=1 and any branching tree count=2..=16:
//   - All aligned 64-key blocks with kb+64 <= nax_end(qpos) = ((qpos-16) & ~63) run pure NAX op_qk + op_pv
//   - Only the final <= 79 prefix tail keys + <= 16 active tree keys (in 1 out of N splits) run 1-key-at-a-time FP32!
template <typename KVEl, bool IS_INT8>
static inline void ops_attn_split_nax_impl(device const float *q_buf,
                                           device const uchar *k_cache,
                                           device const uchar *v_cache,
                                           device const half *k_scales,
                                           device const half *v_scales,
                                           device const float *rel_q,
                                           device const float *rel_proj,
                                           device float2 *part_ml,
                                           device float *part_o,
                                           constant OpsAttnParams &p,
                                           constant OpsTreeMeta &tm,
                                           device const float *sinks,
                                           device const float *gate,
                                           device float *out,
                                           device half *out_h,
                                           threadgroup half *tg_q,
                                           threadgroup half *tg_sp,
                                           threadgroup half4 *tg_rp,
                                           threadgroup half *tg_rq,
                                           threadgroup float *tg_scale_o,
                                           threadgroup float *tg_l,
                                           threadgroup uint *tg_qpos,
                                           threadgroup uint *tg_klo,
                                           threadgroup uint *tg_bounds,
                                           uint3 tgid, uint tid, uint lane, uint sg) {
    constexpr int BM = 32, BK = 64, BD = 128, NSG = 4;
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    uint n_splits = p.splits & 0xFFFFu;
    uint k_base_blk = (p.splits >> 16) & 0xFFFu;
    uint s = tgid.x;
    uint kh = tgid.y;
    uint qt = tgid.z;
    if (s >= n_splits || kh >= p.nk) return;

    uint gqa = p.nq / p.nk;
    uint total_q = p.count * gqa;
    uint tile_q0 = qt * uint(BM);
    if (tile_q0 >= total_q) return;

    bool tree = (tm.tree_mode != 0u);
    bool rel_t = (p.has_sink & 4u) != 0u;
    bool pow2_cap = (p.sliding > 0u) && ((p.kv_cap & (p.kv_cap - 1u)) == 0u);
    uint cap_mask = p.kv_cap - 1u;

    if (sg == 0u) {
        bool v = (lane < p.count);
        uint dep = (v && tree && lane < 16u) ? uint(tm.depths[lane]) : lane;
        uint qp = p.base_pos + dep;
        uint kl = (p.sliding > 0u && qp + 1u > p.sliding) ? (qp + 1u - p.sliding) : 0u;
        if (lane < 16u) {
            tg_qpos[lane] = qp;
            tg_klo[lane] = kl;
        }
        uint mk = simd_min(v ? kl : 0xFFFFFFFFu);
        uint mq0 = simd_min(v ? qp : 0xFFFFFFFFu);
        uint mq1 = simd_max(v ? qp : 0u);
        if (lane == 0u) {
            tg_bounds[0] = mk;
            tg_bounds[1] = mq0;
            tg_bounds[2] = mq1;
        }
    }
    device const float4 *q4 = reinterpret_cast<device const float4 *>(q_buf);
    threadgroup half4 *tg_q4 = reinterpret_cast<threadgroup half4 *>(tg_q);
    float q_scale = p.scale * kLog2E;
    for (uint idx = tid; idx < uint(BM * 32); idx += 128u) {
        uint r = idx >> 5;
        uint d4 = idx & 31u;
        uint qf = tile_q0 + r;
        if (qf < total_q) {
            uint tr = qf / gqa;
            uint hr = kh * gqa + (qf % gqa);
            tg_q4[idx] = half4(q4[(ulong(tr) * p.nq + hr) * 32ul + d4] * q_scale);
        } else {
            tg_q4[idx] = half4(0.0h);
        }
    }
    if (p.d_rel > 0u && p.d_rel <= 16u) {
        for (uint idx = tid; idx < uint(BM) * p.d_rel; idx += 128u) {
            uint r = idx / p.d_rel;
            uint rd = idx % p.d_rel;
            uint qf = tile_q0 + r;
            if (qf < total_q) {
                uint tr = qf / gqa;
                uint hr = kh * gqa + (qf % gqa);
                tg_rq[r * 16u + rd] = half(rel_q[(ulong(tr) * p.nq + hr) * p.d_rel + rd] * kLog2E);
            } else {
                tg_rq[r * 16u + rd] = half(0.0h);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float my_m[8], my_l[8];
    uint my_tr[8], my_qpos[8], my_klo[8], my_nax_end[8];
    ushort my_anc[8];
    bool my_valid[8];
    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 8u; ++ri) {
        uint r = sg + ri * 4u;
        uint qf = tile_q0 + r;
        bool valid = qf < total_q;
        my_valid[ri] = valid;
        uint tr = valid ? (qf / gqa) : 0u;
        uint qp = valid ? tg_qpos[tr] : 0u;
        my_tr[ri] = tr;
        my_qpos[ri] = qp;
        my_klo[ri] = valid ? tg_klo[tr] : 0u;
        my_nax_end[ri] = (qp >= 80u) ? ((qp - 16u) & ~63u) : 0u;
        my_anc[ri] = (valid && tree && tr < 16u) ? tm.anc_mask[tr] : ushort(0u);
        my_m[ri] = -INFINITY;
        my_l[ri] = 0.0f;
    }

    uint min_klo = tg_bounds[0];
    uint min_qpos = tg_bounds[1];
    uint max_qpos = tg_bounds[2];
    uint min_nax_end = (min_qpos >= 80u) ? ((min_qpos - 16u) & ~63u) : 0u;
    uint max_nax_end = (max_qpos >= 80u) ? ((max_qpos - 16u) & ~63u) : 0u;
    uint b_lo = 0u, b_hi = 0u;
    ops_det_kv_block(s, k_base_blk, p.sliding, b_lo, b_hi);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        BM, BK, BD, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        BM, BD, BK, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<NSG>> op_qk;
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<NSG>> op_pv;

    device KVEl *k_base = const_cast<device KVEl *>(reinterpret_cast<device const KVEl *>(k_cache)) + ulong(kh) * 128ul;
    device KVEl *v_base = const_cast<device KVEl *>(reinterpret_cast<device const KVEl *>(v_cache)) + ulong(kh) * 128ul;
    int kv_row_stride = int(p.nk * 128u);
    auto tQ  = tensor<threadgroup half, extents<int, BD, BM>, tensor_inline>(tg_q, extents<int, BD, BM>());
    auto tSP = tensor<threadgroup half, extents<int, BK, BM>, tensor_inline>(tg_sp, extents<int, BK, BM>());
    auto tKd0 = tensor<device KVEl, dextents<int, 2>, tensor_inline>(k_base, dextents<int, 2>(BD, BK), array<int, 2>{1, kv_row_stride});
    auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tKd0), float>();
    auto o_acc = op_pv.template get_destination_cooperative_tensor<decltype(tSP), decltype(tKd0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
        if (o_acc.is_valid_element(i)) o_acc[i] = 0.0f;
    }

    device const float4 *rp4 = reinterpret_cast<device const float4 *>(rel_proj);
    threadgroup const half4 *tg_rq4 = reinterpret_cast<threadgroup const half4 *>(tg_rq);

    // 1) Prefix keys in aligned non-wrapping direct device 64-key NAX chunks.
    uint pref_start = max(b_lo, min_klo & ~63u);
    uint pref_end = min(b_hi, p.base_pos);
    for (uint kb = pref_start; kb < pref_end; ) {
        uint slot0 = (p.sliding > 0u) ? (pow2_cap ? (kb & cap_mask) : (kb % p.kv_cap)) : kb;
        uint n_k = min(uint(BK), pref_end - kb);
        if (p.sliding > 0u) n_k = min(n_k, p.kv_cap - slot0);
        bool any_nax_row = (n_k == uint(BK)) && (kb + uint(BK) <= max_nax_end);
        bool any_tail_row = (n_k < uint(BK)) || (kb + uint(BK) > min_nax_end);

        auto tKd = tensor<device KVEl, dextents<int, 2>, tensor_inline>(
            k_base + ulong(slot0) * ulong(kv_row_stride), dextents<int, 2>(BD, int(n_k)), array<int, 2>{1, kv_row_stride});
        op_qk.run(tQ, tKd, s_acc);

        uint d_lo = (min_qpos >= kb + n_k - 1u) ? (min_qpos - (kb + n_k - 1u)) : 0u;
        bool has_rel_tile = (p.d_rel > 0u && p.d_rel <= 16u && d_lo < p.rel_extent && max_qpos >= kb);
        bool stage_rp = false;
        if (has_rel_tile && rel_t && p.d_rel == 16u) {
            uint d_hi = min(p.rel_extent - 1u, max_qpos - kb);
            uint n_dist = (d_lo <= d_hi) ? (d_hi - d_lo + 1u) : 0u;
            if (n_dist > 0u && n_dist <= 80u) {
                stage_rp = true;
                uint n_v4 = n_dist * 4u;
                for (uint idx = tid; idx < n_v4; idx += 128u) {
                    uint di = idx >> 2;
                    uint c4 = idx & 3u;
                    tg_rp[idx] = half4(rp4[ulong(d_lo + di) * 4ul + c4]);
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            if (s_acc.is_valid_element(i)) {
                auto coord = s_acc.get_multidimensional_index(i);
                uint col = uint(coord[0]);
                float val = s_acc[i];
                if (IS_INT8) {
                    float ks = (col < n_k) ? float(k_scales[ulong(slot0 + col) * p.nk + kh]) : 0.0f;
                    val *= ks;
                }
                tg_sp[uint(coord[1]) * 64u + col] = half(val);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (any_nax_row) {
            uint ka = kb + lane;
            uint kb2 = kb + lane + 32u;
            float vs_a = IS_INT8 ? (float(v_scales[ulong(slot0 + lane) * p.nk + kh]) * 128.0f) : 1.0f;
            float vs_b = IS_INT8 ? (float(v_scales[ulong(slot0 + lane + 32u) * p.nk + kh]) * 128.0f) : 1.0f;
            #pragma clang loop unroll(full)
            for (uint ri = 0u; ri < 8u; ++ri) {
                uint r = sg + ri * 4u;
                bool is_nax = my_valid[ri] && (kb + uint(BK) <= my_nax_end[ri]);
                if (is_nax) {
                    uint qpos = my_qpos[ri];
                    uint klo = my_klo[ri];
                    bool va = (ka >= klo);
                    bool vb = (kb2 >= klo);
                    float sa = va ? float(tg_sp[r * 64u + lane]) : -INFINITY;
                    float sb = vb ? float(tg_sp[r * 64u + lane + 32u]) : -INFINITY;
                    if (has_rel_tile) {
                        if (stage_rp) {
                            half4 rq0 = tg_rq4[r * 4u + 0u], rq1 = tg_rq4[r * 4u + 1u];
                            half4 rq2 = tg_rq4[r * 4u + 2u], rq3 = tg_rq4[r * 4u + 3u];
                            if (va) {
                                uint dist = qpos - ka;
                                if (dist < p.rel_extent) {
                                    uint d4 = (dist - d_lo) * 4u;
                                    sa += float(dot(rq0, tg_rp[d4 + 0u]) + dot(rq1, tg_rp[d4 + 1u]))
                                        + float(dot(rq2, tg_rp[d4 + 2u]) + dot(rq3, tg_rp[d4 + 3u]));
                                }
                            }
                            if (vb) {
                                uint dist = qpos - kb2;
                                if (dist < p.rel_extent) {
                                    uint d4 = (dist - d_lo) * 4u;
                                    sb += float(dot(rq0, tg_rp[d4 + 0u]) + dot(rq1, tg_rp[d4 + 1u]))
                                        + float(dot(rq2, tg_rp[d4 + 2u]) + dot(rq3, tg_rp[d4 + 3u]));
                                }
                            }
                        } else {
                            uint rb_base = r * 16u;
                            if (va) {
                                uint dist = qpos - ka;
                                if (dist < p.rel_extent) {
                                    float rb = 0.0f;
                                    for (uint rd = 0u; rd < p.d_rel; ++rd) {
                                        float rpv = rel_t ? rel_proj[ulong(dist) * p.d_rel + rd] : rel_proj[ulong(rd) * p.rel_extent + dist];
                                        rb = fma(float(tg_rq[rb_base + rd]), rpv, rb);
                                    }
                                    sa += rb;
                                }
                            }
                            if (vb) {
                                uint dist = qpos - kb2;
                                if (dist < p.rel_extent) {
                                    float rb = 0.0f;
                                    for (uint rd = 0u; rd < p.d_rel; ++rd) {
                                        float rpv = rel_t ? rel_proj[ulong(dist) * p.d_rel + rd] : rel_proj[ulong(rd) * p.rel_extent + dist];
                                        rb = fma(float(tg_rq[rb_base + rd]), rpv, rb);
                                    }
                                    sb += rb;
                                }
                            }
                        }
                    }
                    float m_tile = simd_max(max(sa, sb));
                    float m_old = my_m[ri];
                    float m_new = max(m_old, m_tile);
                    float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
                    float pa = (va && isfinite(m_new)) ? exp2(sa - m_new) : 0.0f;
                    float pb = (vb && isfinite(m_new)) ? exp2(sb - m_new) : 0.0f;
                    float l_tile = simd_sum(pa + pb);
                    my_m[ri] = m_new;
                    my_l[ri] = my_l[ri] * alpha + l_tile;
                    tg_sp[r * 64u + lane] = half(pa * vs_a);
                    tg_sp[r * 64u + lane + 32u] = half(pb * vs_b);
                    if (lane == 0u) tg_scale_o[r] = alpha;
                } else {
                    tg_sp[r * 64u + lane] = 0.0h;
                    tg_sp[r * 64u + lane + 32u] = 0.0h;
                    if (lane == 0u) tg_scale_o[r] = 1.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
                if (o_acc.is_valid_element(i)) o_acc[i] *= tg_scale_o[o_acc.get_multidimensional_index(i)[1]];
            }
            auto tVd = tensor<device KVEl, dextents<int, 2>, tensor_inline>(
                v_base + ulong(slot0) * ulong(kv_row_stride), dextents<int, 2>(BD, int(n_k)), array<int, 2>{1, kv_row_stride});
            op_pv.run(tSP, tVd, o_acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (any_tail_row) {
            if (any_nax_row) {
                // Re-populate raw scores in tg_sp for the mixed boundary block (at most 1 split out of 50!)
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
                    if (s_acc.is_valid_element(i)) {
                        auto coord = s_acc.get_multidimensional_index(i);
                        uint col = uint(coord[0]);
                        float val = s_acc[i];
                        if (IS_INT8) {
                            float ks = (col < n_k) ? float(k_scales[ulong(slot0 + col) * p.nk + kh]) : 0.0f;
                            val *= ks;
                        }
                        tg_sp[uint(coord[1]) * 64u + col] = half(val);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            // Exact 1-key-at-a-time online softmax for tail rows (0.000e0 identical across count = 1..=16!).
            for (uint j = 0u; j < n_k; ++j) {
                uint kp = kb + j;
                float vs_j = IS_INT8 ? (float(v_scales[ulong(slot0 + j) * p.nk + kh]) * 128.0f) : 1.0f;
                #pragma clang loop unroll(full)
                for (uint ri = 0u; ri < 8u; ++ri) {
                    uint r = sg + ri * 4u;
                    bool is_tail = my_valid[ri] && (!any_nax_row || (kb + uint(BK) > my_nax_end[ri]));
                    if (is_tail && kp >= my_klo[ri]) {
                        float sa = float(tg_sp[r * 64u + j]);
                        if (has_rel_tile) {
                            uint dist = my_qpos[ri] - kp;
                            if (dist < p.rel_extent) {
                                if (stage_rp) {
                                    uint d4 = (dist - d_lo) * 4u;
                                    sa += float(dot(tg_rq4[r * 4u + 0u], tg_rp[d4 + 0u]) + dot(tg_rq4[r * 4u + 1u], tg_rp[d4 + 1u]))
                                        + float(dot(tg_rq4[r * 4u + 2u], tg_rp[d4 + 2u]) + dot(tg_rq4[r * 4u + 3u], tg_rp[d4 + 3u]));
                                } else {
                                    uint rb_base = r * 16u;
                                    float rb = 0.0f;
                                    for (uint rd = 0u; rd < p.d_rel; ++rd) {
                                        float rpv = rel_t ? rel_proj[ulong(dist) * p.d_rel + rd] : rel_proj[ulong(rd) * p.rel_extent + dist];
                                        rb = fma(float(tg_rq[rb_base + rd]), rpv, rb);
                                    }
                                    sa += rb;
                                }
                            }
                        }
                        float m_old = my_m[ri];
                        float m_new = max(m_old, sa);
                        float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
                        float pv = isfinite(m_new) ? exp2(sa - m_new) : 0.0f;
                        my_m[ri] = m_new;
                        my_l[ri] = my_l[ri] * alpha + pv;
                        if (lane == 0u) {
                            tg_scale_o[r] = alpha;
                            tg_l[r] = pv * vs_j;
                        }
                    } else if (lane == 0u) {
                        tg_scale_o[r] = 1.0f;
                        tg_l[r] = 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
                    if (o_acc.is_valid_element(i)) {
                        auto coord = o_acc.get_multidimensional_index(i);
                        uint r = uint(coord[1]);
                        float pv = tg_l[r];
                        float al = tg_scale_o[r];
                        if (pv != 0.0f) {
                            uint d = uint(coord[0]);
                            o_acc[i] = fma(pv, float(v_base[ulong(slot0 + j) * ulong(kv_row_stride) + d]), o_acc[i] * al);
                        } else if (al != 1.0f) {
                            o_acc[i] *= al;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        kb += n_k;
    }

    // 2) Active batch / tree keys (<= 16 nodes) with exact 1-key-at-a-time online softmax!
    if (b_hi > p.base_pos && b_lo <= max_qpos) {
        uint cnt = p.count;
        bool has_rel = (p.d_rel > 0u && p.d_rel <= 16u);
        if (has_rel && rel_t && p.d_rel == 16u && tid < 64u) {
            uint di = tid >> 2;
            uint c4 = tid & 3u;
            tg_rp[tid] = half4(rp4[ulong(di) * 4ul + c4]);
        }
        for (uint j0 = 0u; j0 < cnt; ) {
            uint pos0 = p.base_pos + j0;
            uint slot0 = (p.sliding > 0u) ? (pow2_cap ? (pos0 & cap_mask) : (pos0 % p.kv_cap)) : pos0;
            uint n_k = cnt - j0;
            if (p.sliding > 0u) n_k = min(n_k, p.kv_cap - slot0);

            auto tKd = tensor<device KVEl, dextents<int, 2>, tensor_inline>(
                k_base + ulong(slot0) * ulong(kv_row_stride), dextents<int, 2>(BD, int(n_k)), array<int, 2>{1, kv_row_stride});
            op_qk.run(tQ, tKd, s_acc);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
                if (s_acc.is_valid_element(i)) {
                    auto coord = s_acc.get_multidimensional_index(i);
                    uint col = uint(coord[0]);
                    float val = s_acc[i];
                    if (IS_INT8) {
                        float ks = (col < n_k) ? float(k_scales[ulong(slot0 + col) * p.nk + kh]) : 0.0f;
                        val *= ks;
                    }
                    tg_sp[uint(coord[1]) * 64u + col] = half(val);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint jj = 0u; jj < n_k; ++jj) {
                uint j = j0 + jj;
                uint j_dep = (tree && j < 16u) ? uint(tm.depths[j]) : j;
                uint k_log_pos = p.base_pos + j_dep;
                if (k_log_pos < b_lo || k_log_pos >= b_hi) continue;
                float vs_j = IS_INT8 ? (float(v_scales[ulong(slot0 + jj) * p.nk + kh]) * 128.0f) : 1.0f;
                #pragma clang loop unroll(full)
                for (uint ri = 0u; ri < 8u; ++ri) {
                    uint r = sg + ri * 4u;
                    bool causal_ok = tree ? (((my_anc[ri] >> j) & 1u) != 0u) : (j <= my_tr[ri]);
                    bool va = my_valid[ri] && causal_ok && (k_log_pos >= my_klo[ri]);
                    if (va) {
                        float sa = float(tg_sp[r * 64u + jj]);
                        if (has_rel) {
                            uint dist = my_qpos[ri] - k_log_pos;
                            if (dist < p.rel_extent) {
                                if (rel_t && p.d_rel == 16u && dist < 16u) {
                                    uint d4 = dist * 4u;
                                    sa += float(dot(tg_rq4[r * 4u + 0u], tg_rp[d4 + 0u]) + dot(tg_rq4[r * 4u + 1u], tg_rp[d4 + 1u]))
                                        + float(dot(tg_rq4[r * 4u + 2u], tg_rp[d4 + 2u]) + dot(tg_rq4[r * 4u + 3u], tg_rp[d4 + 3u]));
                                } else {
                                    uint rb_base = r * 16u;
                                    float rb = 0.0f;
                                    for (uint rd = 0u; rd < p.d_rel; ++rd) {
                                        float rpv = rel_t ? rel_proj[ulong(dist) * p.d_rel + rd] : rel_proj[ulong(rd) * p.rel_extent + dist];
                                        rb = fma(float(tg_rq[rb_base + rd]), rpv, rb);
                                    }
                                    sa += rb;
                                }
                            }
                        }
                        float m_old = my_m[ri];
                        float m_new = max(m_old, sa);
                        float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
                        float pv = isfinite(m_new) ? exp2(sa - m_new) : 0.0f;
                        my_m[ri] = m_new;
                        my_l[ri] = my_l[ri] * alpha + pv;
                        if (lane == 0u) {
                            tg_scale_o[r] = alpha;
                            tg_l[r] = pv * vs_j;
                        }
                    } else if (lane == 0u) {
                        tg_scale_o[r] = 1.0f;
                        tg_l[r] = 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
                    if (o_acc.is_valid_element(i)) {
                        auto coord = o_acc.get_multidimensional_index(i);
                        uint r = uint(coord[1]);
                        float pv = tg_l[r];
                        float al = tg_scale_o[r];
                        if (pv != 0.0f) {
                            uint d = uint(coord[0]);
                            o_acc[i] = fma(pv, float(v_base[ulong(slot0 + jj) * ulong(kv_row_stride) + d]), o_acc[i] * al);
                        } else if (al != 1.0f) {
                            o_acc[i] *= al;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            j0 += n_k;
        }
    }

    // 3) Direct FP32 register epilogue -> part_ml / part_o (always reduced by ops_attn_split_reduce -> 0.000e0 across n_splits=1 vs >1!)
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 8u; ++ri) {
            uint r = sg + ri * 4u;
            if (my_valid[ri]) {
                uint qf = tile_q0 + r;
                uint tr = qf / gqa;
                uint hr = kh * gqa + (qf % gqa);
                ulong pidx = (ulong(tr) * p.nq + hr) * n_splits + s;
                float ml_x = (my_l[ri] > 0.0f) ? (my_m[ri] * kLn2) : -1e30f;
                part_ml[pidx] = float2(ml_x, my_l[ri]);
            }
        }
    }

    float out_scale = IS_INT8 ? (1.0f / 128.0f) : 1.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
        if (o_acc.is_valid_element(i)) {
            auto coord = o_acc.get_multidimensional_index(i);
            uint d = uint(coord[0]);
            uint r = uint(coord[1]);
            uint qf = tile_q0 + r;
            if (qf < total_q) {
                uint tr = qf / gqa;
                uint hr = kh * gqa + (qf % gqa);
                ulong pidx = (ulong(tr) * p.nq + hr) * n_splits + s;
                part_o[pidx * 128ul + d] = o_acc[i] * out_scale;
            }
        }
    }
}

kernel void ops_attn_split_nax(device const float *q_buf [[buffer(0)]],
                               device const uchar *k_cache [[buffer(1)]],
                               device const uchar *v_cache [[buffer(2)]],
                               device const half *k_scales [[buffer(3)]],
                               device const half *v_scales [[buffer(4)]],
                               device const float *rel_q [[buffer(5)]],
                               device const float *rel_proj [[buffer(6)]],
                               device float2 *part_ml [[buffer(7)]],
                               device float *part_o [[buffer(8)]],
                               constant OpsAttnParams &p [[buffer(9)]],
                               constant OpsTreeMeta &tm [[buffer(10)]],
                               device const float *sinks [[buffer(11)]],
                               device const float *gate [[buffer(12)]],
                               device float *out [[buffer(13)]],
                               device half *out_h [[buffer(14)]],
                               uint3 tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half tg_q[32 * 128];
    threadgroup half tg_sp[32 * 64];
    threadgroup half4 tg_rp[80 * 4];
    threadgroup half tg_rq[32 * 16];
    threadgroup float tg_scale_o[32];
    threadgroup float tg_l[32];
    threadgroup uint tg_qpos[16];
    threadgroup uint tg_klo[16];
    threadgroup uint tg_bounds[3];
    ops_attn_split_nax_impl<int8_t, true>(q_buf, k_cache, v_cache, k_scales, v_scales, rel_q, rel_proj,
                                          part_ml, part_o, p, tm, sinks, gate, out, out_h,
                                          tg_q, tg_sp, tg_rp, tg_rq, tg_scale_o, tg_l, tg_qpos, tg_klo, tg_bounds,
                                          tgid, tid, lane, sg);
}

kernel void ops_attn_split_nax_fp16(device const float *q_buf [[buffer(0)]],
                                    device const uchar *k_cache [[buffer(1)]],
                                    device const uchar *v_cache [[buffer(2)]],
                                    device const half *k_scales [[buffer(3)]],
                                    device const half *v_scales [[buffer(4)]],
                                    device const float *rel_q [[buffer(5)]],
                                    device const float *rel_proj [[buffer(6)]],
                                    device float2 *part_ml [[buffer(7)]],
                                    device float *part_o [[buffer(8)]],
                                    constant OpsAttnParams &p [[buffer(9)]],
                                    constant OpsTreeMeta &tm [[buffer(10)]],
                                    device const float *sinks [[buffer(11)]],
                                    device const float *gate [[buffer(12)]],
                                    device float *out [[buffer(13)]],
                                    device half *out_h [[buffer(14)]],
                                    uint3 tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half tg_q[32 * 128];
    threadgroup half tg_sp[32 * 64];
    threadgroup half4 tg_rp[80 * 4];
    threadgroup half tg_rq[32 * 16];
    threadgroup float tg_scale_o[32];
    threadgroup float tg_l[32];
    threadgroup uint tg_qpos[16];
    threadgroup uint tg_klo[16];
    threadgroup uint tg_bounds[3];
    ops_attn_split_nax_impl<half, false>(q_buf, k_cache, v_cache, k_scales, v_scales, rel_q, rel_proj,
                                         part_ml, part_o, p, tm, sinks, gate, out, out_h,
                                         tg_q, tg_sp, tg_rp, tg_rq, tg_scale_o, tg_l, tg_qpos, tg_klo, tg_bounds,
                                         tgid, tid, lane, sg);
}
#endif

struct OpsLogitParams {
    uint vocab;
    uint unpadded_vocab;
    float softcap;
    float scale;
};

// Apply optional logit scale & softcapping (`tanh(x * scale / cap) * cap`) and parallel greedy argmax over `0..unpadded_vocab`.
kernel void ops_logit_softcap_greedy(device float *logits [[buffer(0)]],
                                     device uint *win_ids [[buffer(1)]],
                                     device float *win_vals [[buffer(2)]],
                                     constant OpsLogitParams &p [[buffer(3)]],
                                     uint tgid [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm_v[8];
    threadgroup uint sm_i[8];
    uint start = tgid * 512u;
    float best_v = -1e30f;
    uint best_i = 0u;
    bool has_scale = (p.scale > 0.0f && p.scale != 1.0f);
    for (uint j = 0u; j < 2u; ++j) {
        uint idx = start + j * 256u + tid;
        if (idx < p.unpadded_vocab) {
            float v = logits[idx];
            if (has_scale) {
                v *= p.scale;
            }
            if (p.softcap > 0.0f) {
                v = ops_tanh(v / p.softcap) * p.softcap;
            }
            if (has_scale || p.softcap > 0.0f) {
                logits[idx] = v;
            }
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
    }
    // SIMD reduction (exact lowest-index tie break)
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        sm_v[sg] = best_v;
        sm_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sm_v[lane] : -1e30f;
        uint id = (lane < 8u) ? sm_i[lane] : 0xFFFFFFFFu;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            uint oi = simd_shuffle_down(id, off);
            if (ov > v || (ov == v && oi < id)) {
                v = ov;
                id = oi;
            }
        }
        if (lane == 0u) {
            win_vals[tgid] = v;
            win_ids[tgid] = id;
        }
    }
}

// ============================================================================
// General Modular Primitives for Speculative Drafting / DSpark / Transformers
// ============================================================================

struct OpsMixNormParams {
    uint count;
    uint dim;
    uint n_taps;
    uint tap_stride_rows; // row stride between taps in `[n_taps, tap_stride_rows, dim]`
    float eps;
    float alphas[4];
};

// Weighted tap mixture + weighted RMSNorm:
// out[t, d] = rms_norm(sum_{k=0..n_taps-1} alphas[k] * taps[k, t, d], gamma, eps).
kernel void ops_mix_rms_norm(device const float *taps [[buffer(0)]],
                             device const float *gamma [[buffer(1)]],
                             device float *out [[buffer(2)]],
                             constant OpsMixNormParams &p [[buffer(3)]],
                             uint t [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[8];
    threadgroup float tmp[4096];
    if (t >= p.count || p.dim > 4096u || (p.dim & 3u) != 0u) return;
    uint dim4 = p.dim >> 2;
    ulong tap_stride4 = ulong(p.tap_stride_rows) * dim4;
    ulong tok_off4 = ulong(t) * dim4;
    device const float4 *t4 = reinterpret_cast<device const float4 *>(taps);
    device const float4 *g4 = reinterpret_cast<device const float4 *>(gamma);
    device float4 *o4 = reinterpret_cast<device float4 *>(out) + tok_off4;
    threadgroup float4 *tmp4 = reinterpret_cast<threadgroup float4 *>(tmp);

    float sq = 0.0f;
    for (uint d = tid; d < dim4; d += 256u) {
        float4 acc = float4(0.0f);
        for (uint k = 0u; k < p.n_taps; ++k) {
            acc += p.alphas[k] * t4[ulong(k) * tap_stride4 + tok_off4 + d];
        }
        tmp4[d] = acc;
        sq += dot(acc, acc);
    }
    sq = simd_sum(sq);
    if (lane == 0u) sm[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (uint d = tid; d < dim4; d += 256u) {
        o4[d] = tmp4[d] * inv * g4[d];
    }
}

struct OpsQkRopeParams {
    uint count;
    uint n_heads;
    uint head_dim;
    uint base_pos;
    uint has_norm;   // 0 = none, 1 = weighted gamma, 2 = unweighted
    float eps;
    float rope_theta; // <= 0.0 = NoPE (skip rotation)
    float scale;      // <= 0.0 or 1.0 = no extra scaling
};

// In-place per-head RMSNorm (optional weighted `gamma[head_dim]` or unweighted) + optional scale + NeoX half-split RoPE.
// Grid: (n_heads, count, 1), TG = 32 (1 SIMD/head, supports head_dim <= 256 even).
kernel void ops_qk_norm_rope(device float *buf [[buffer(0)]],
                             device const float *gamma [[buffer(1)]],
                             constant OpsQkRopeParams &p [[buffer(2)]],
                             constant OpsTreeMeta &tm [[buffer(3)]],
                             uint2 tgid [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.count || p.head_dim > 256u || (p.head_dim & 1u) != 0u) return;
    ulong base = (ulong(t) * p.n_heads + h) * p.head_dim;
    uint half_hd = p.head_dim >> 1;
    uint pairs = (half_hd + 31u) / 32u;
    float lo[4] = {};
    float hi[4] = {};
    float sq = 0.0f;
    for (uint e = 0u; e < pairs; ++e) {
        uint d = e * 32u + lane;
        if (d < half_hd) {
            float a = buf[base + d];
            float b = buf[base + half_hd + d];
            lo[e] = a;
            hi[e] = b;
            sq += a * a + b * b;
        }
    }
    float sc = (p.scale > 0.0f) ? p.scale : 1.0f;
    float inv = ((p.has_norm != 0u) ? rsqrt(simd_sum(sq) / float(p.head_dim) + p.eps) : 1.0f) * sc;
    bool use_gamma = (p.has_norm == 1u);
    bool do_rope = (p.rope_theta > 0.0f);
    float pos = float(p.base_pos + ((tm.tree_mode != 0u && t < 16u) ? uint(tm.depths[t]) : t));
    float inv_hd = 2.0f / float(p.head_dim);
    for (uint e = 0u; e < pairs; ++e) {
        uint d = e * 32u + lane;
        if (d < half_hd) {
            float a = lo[e] * inv * (use_gamma ? gamma[d] : 1.0f);
            float b = hi[e] * inv * (use_gamma ? gamma[half_hd + d] : 1.0f);
            if (do_rope) {
                float ang = pos * pow(p.rope_theta, -float(d) * inv_hd);
                float s = sin(ang);
                float c = cos(ang);
                buf[base + d]           = a * c - b * s;
                buf[base + half_hd + d] = b * c + a * s;
            } else {
                buf[base + d]           = a;
                buf[base + half_hd + d] = b;
            }
        }
    }
}

// Vectorized SwiGLU elementwise: out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i].
kernel void ops_swiglu_mul(device const float4 *gate [[buffer(0)]],
                           device const float4 *up [[buffer(1)]],
                           device float4 *out [[buffer(2)]],
                           constant uint &n4 [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= n4) return;
    float4 g = gate[gid];
    out[gid] = (g / (float4(1.0f) + exp(-g))) * up[gid];
}

// Vectorized in-place residual add: dst[i] += src[i].
kernel void ops_add_resid(device float4 *dst [[buffer(0)]],
                          device const float4 *src [[buffer(1)]],
                          constant uint &n4 [[buffer(2)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid >= n4) return;
    dst[gid] += src[gid];
}

struct OpsConvHistParams {
    uint count;    // number of verify tokens (save mode) or accepted keep count (restore mode)
    uint channels; // channels (multiple of 4)
    uint mode;     // 0 = save [state[0..3], x[0..count]] -> hist; 1 = restore hist[keep..keep+3] -> state[0..3]
    uint pad0;
};

// Zero-replay exact ShortConv / DynShortConv rolling [3, channels] state history save & rollback
// (mode 0 = save, mode 1 = linear rollback at p.count, mode 2 = tree accept using packed rows in p.pad0).
kernel void ops_conv_hist(device float *state [[buffer(0)]],
                          device const float *x [[buffer(1)]],
                          device float *hist [[buffer(2)]],
                          constant OpsConvHistParams &p [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint ch4 = p.channels >> 2;
    uint d4 = gid.x;
    uint row = gid.y;
    if (d4 >= ch4) return;
    device float4 *st4 = reinterpret_cast<device float4 *>(state);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    device float4 *h4 = reinterpret_cast<device float4 *>(hist);
    if (p.mode == 0u) {
        if (row < 3u) {
            h4[ulong(row) * ch4 + d4] = st4[ulong(row) * ch4 + d4];
        } else if (row < 3u + p.count) {
            h4[ulong(row) * ch4 + d4] = x4[ulong(row - 3u) * ch4 + d4];
        }
    } else if (p.mode == 2u) {
        if (row < 3u) {
            uint src_row = (p.pad0 >> (row * 8u)) & 0xFFu;
            st4[ulong(row) * ch4 + d4] = h4[ulong(src_row) * ch4 + d4];
        }
    } else {
        if (row < 3u) {
            st4[ulong(row) * ch4 + d4] = h4[ulong(p.count + row) * ch4 + d4];
        }
    }
}

struct OpsConvRestoreItem {
    uint64_t state_addr;
    uint64_t hist_addr;
    uint ch4;
    uint pad;
};

// Single-dispatch batched ConvHist rollback across ALL conv states (192 dispatches -> 1!).
// Grid: (max_ch4, 3, n_items). p = (n_items, packed_rows, 0, 0).
kernel void ops_conv_hist_restore_batch(device const OpsConvRestoreItem *items [[buffer(0)]],
                                        constant uint4 &p [[buffer(1)]],
                                        uint3 gid [[thread_position_in_grid]]) {
    uint item_idx = gid.z;
    uint row = gid.y;
    uint d4 = gid.x;
    if (item_idx >= p.x || row >= 3u) return;
    OpsConvRestoreItem it = items[item_idx];
    if (d4 >= it.ch4) return;
    uint src_row = (p.y >> (row * 8u)) & 0xFFu;
    device float4 *st4 = reinterpret_cast<device float4 *>(it.state_addr);
    device const float4 *h4 = reinterpret_cast<device const float4 *>(it.hist_addr);
    st4[ulong(row) * it.ch4 + d4] = h4[ulong(src_row) * it.ch4 + d4];
}

struct OpsBatchHeadParams {
    uint count;          // 1..8
    uint cols;           // hidden (multiple of 64, <= 4096)
    uint vocab;
    uint unpadded_vocab;
    uint write_f16;      // 0 = argmax -> win_ids/win_vals; 1 = write FP16 logits[count, unpadded_vocab]
    float softcap;
    uint n_tiles;
    float logit_scale;
};

// Convert X[M, cols] FP32 -> X_h[M, cols] FP16 and exact FP32 group-64 sums X_sum[M, cols/64].
// Grid: (cols / 64, M, 1), TG = 32 (1 SIMD per group of 64 elements).
kernel void ops_f32_to_half_sum(device const float *x [[buffer(0)]],
                                device half *x_h [[buffer(1)]],
                                device float *x_sum [[buffer(2)]],
                                constant uint2 &dims [[buffer(3)]],
                                uint2 gid [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint g = gid.x;
    uint r = gid.y;
    uint cols = dims.y;
    uint G = cols >> 6;
    if (r >= dims.x || g >= G) return;
    ulong base = ulong(r) * cols + ulong(g) * 64u + ulong(lane) * 2u;
    float a = x[base];
    float b = x[base + 1u];
    x_h[base] = half(a);
    x_h[base + 1u] = half(b);
    float s = simd_sum(a + b);
    if (lane == 0u) x_sum[ulong(r) * G + g] = s;
}

// High-BW batched Affine 4-bit g64 LM Head for M = 1..8 tokens reading the 260 MB weights ONCE!
// Metal 3.2 SIMT path: stages 256-col chunks of x_h[0..count] in 4 KB SRAM with pure register accumulators!
// Grid: ((unpadded_vocab + 511) / 512, 1, 1), TG = 256 (8 SIMDs x 64 iters = 512 rows/TG).
kernel void ops_affine4_batch_head(device const half *x_h [[buffer(0)]],
                                   device const float *x_sum [[buffer(1)]],
                                   device const uint *w_base [[buffer(2)]],
                                   device const ushort *s_base [[buffer(3)]],
                                   device const ushort *b_base [[buffer(4)]],
                                   device uint *win_ids [[buffer(5)]],
                                   device float *win_vals [[buffer(6)]],
                                   device half *logits_f16 [[buffer(7)]],
                                   constant OpsBatchHeadParams &p [[buffer(8)]],
                                   uint tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half x_tg[8 * 256];
    threadgroup float xs_tg[8 * 4];
    threadgroup float sm_v[8][8];
    threadgroup uint sm_i[8][8];
    uint n = p.count;
    if (n == 0u || n > 8u) return;
    uint words_per_row = p.cols >> 3;
    uint cols4 = p.cols >> 2;
    uint ng = p.cols >> 6;
    uint lane_in_g = lane & 7u;
    uint g_in_iter = lane >> 3;
    device const half4 *xh4 = reinterpret_cast<device const half4 *>(x_h);
    threadgroup half4 *xt4 = reinterpret_cast<threadgroup half4 *>(x_tg);
    uint tile_start = tgid * 512u;

    float bv0 = -1e30f, bv1 = -1e30f, bv2 = -1e30f, bv3 = -1e30f;
    float bv4 = -1e30f, bv5 = -1e30f, bv6 = -1e30f, bv7 = -1e30f;
    uint bi0 = 0xFFFFFFFFu, bi1 = 0xFFFFFFFFu, bi2 = 0xFFFFFFFFu, bi3 = 0xFFFFFFFFu;
    uint bi4 = 0xFFFFFFFFu, bi5 = 0xFFFFFFFFu, bi6 = 0xFFFFFFFFu, bi7 = 0xFFFFFFFFu;

    for (uint iter = 0u; iter < 64u; ++iter) {
        uint r = tile_start + iter * 8u + sg;
        bool r_valid = r < p.unpadded_vocab;
        device const uint *wr = r_valid ? (w_base + ulong(r) * words_per_row) : w_base;
        device const ushort *sr = r_valid ? (s_base + ulong(r) * ng) : s_base;
        device const ushort *br = r_valid ? (b_base + ulong(r) * ng) : b_base;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint col = 0u; col < p.cols; col += 256u) {
            uint g0 = col >> 6;
            uint n_gchunk = min(4u, ng - g0);
            uint n_h4 = min(64u, cols4 - (col >> 2));
            uint total_h4 = n * n_h4;
            for (uint idx = tid; idx < total_h4; idx += 256u) {
                uint t = idx / n_h4;
                uint o = idx - t * n_h4;
                xt4[t * 64u + o] = xh4[ulong(t) * cols4 + (col >> 2) + o];
            }
            uint total_gs = n * n_gchunk;
            if (tid < total_gs) {
                uint t = tid / n_gchunk;
                uint gl = tid - t * n_gchunk;
                xs_tg[t * 4u + gl] = x_sum[ulong(t) * ng + g0 + gl];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint wi = (col >> 3) + lane;
            if (r_valid && wi < words_per_row) {
                uint gi = g0 + g_in_iter;
                uint pw = wr[wi];
                float sc = unpack_bf16_1(sr[gi]);
                float bi = (lane_in_g == 0u) ? unpack_bf16_1(br[gi]) : 0.0f;
                half4 na = half4(pw & 15u, (pw >> 4) & 15u, (pw >> 8) & 15u, (pw >> 12) & 15u);
                half4 nb = half4((pw >> 16) & 15u, (pw >> 20) & 15u, (pw >> 24) & 15u, pw >> 28);
                uint lx = lane * 2u;
                #define BH_ACC(K) do { \
                    float d = float(dot(na, xt4[(K) * 64u + lx]) + dot(nb, xt4[(K) * 64u + lx + 1u])); \
                    a##K = fma(d, sc, a##K); \
                    if (lane_in_g == 0u) a##K = fma(xs_tg[(K) * 4u + g_in_iter], bi, a##K); \
                } while (0)
                BH_ACC(0);
                if (n > 1u) { BH_ACC(1); }
                if (n > 2u) { BH_ACC(2); }
                if (n > 3u) { BH_ACC(3); }
                if (n > 4u) { BH_ACC(4); }
                if (n > 5u) { BH_ACC(5); }
                if (n > 6u) { BH_ACC(6); }
                if (n > 7u) { BH_ACC(7); }
                #undef BH_ACC
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (r_valid) {
            #define BH_DONE(K) do { \
                float v = simd_sum(a##K); \
                if (lane == 0u) { \
                    if (p.logit_scale > 0.0f && p.logit_scale != 1.0f) v *= p.logit_scale; \
                    if (p.write_f16 != 0u) { \
                        logits_f16[ulong(K) * p.unpadded_vocab + r] = half(clamp(v, -65504.0f, 65504.0f)); \
                    } else { \
                        if (p.softcap > 0.0f) v = ops_tanh(v / p.softcap) * p.softcap; \
                        if (v > bv##K || (v == bv##K && r < bi##K)) { bv##K = v; bi##K = r; } \
                    } \
                } \
            } while (0)
            BH_DONE(0);
            if (n > 1u) { BH_DONE(1); }
            if (n > 2u) { BH_DONE(2); }
            if (n > 3u) { BH_DONE(3); }
            if (n > 4u) { BH_DONE(4); }
            if (n > 5u) { BH_DONE(5); }
            if (n > 6u) { BH_DONE(6); }
            if (n > 7u) { BH_DONE(7); }
            #undef BH_DONE
        }
    }
    if (p.write_f16 != 0u) return;
    if (lane == 0u) {
        sm_v[0][sg] = bv0; sm_i[0][sg] = bi0;
        if (n > 1u) { sm_v[1][sg] = bv1; sm_i[1][sg] = bi1; }
        if (n > 2u) { sm_v[2][sg] = bv2; sm_i[2][sg] = bi2; }
        if (n > 3u) { sm_v[3][sg] = bv3; sm_i[3][sg] = bi3; }
        if (n > 4u) { sm_v[4][sg] = bv4; sm_i[4][sg] = bi4; }
        if (n > 5u) { sm_v[5][sg] = bv5; sm_i[5][sg] = bi5; }
        if (n > 6u) { sm_v[6][sg] = bv6; sm_i[6][sg] = bi6; }
        if (n > 7u) { sm_v[7][sg] = bv7; sm_i[7][sg] = bi7; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < n) {
        float v = (lane < 8u) ? sm_v[sg][lane] : -1e30f;
        uint id = (lane < 8u) ? sm_i[sg][lane] : 0xFFFFFFFFu;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            uint oi = simd_shuffle_down(id, off);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (lane == 0u) {
            win_vals[ulong(sg) * p.n_tiles + tgid] = v;
            win_ids[ulong(sg) * p.n_tiles + tgid] = id;
        }
    }
}

#if __METAL_VERSION__ >= 410 && defined(__HAVE_TENSOR__) && defined(__HAVE_PACKED_NUMERIC__)
// Metal 4.1 Hardware uint4b_format NAX batched Affine 4-bit g64 LM Head (M = 1..16, BM=16 BN=128 BK=64 NSG=4, 8 KB SRAM!).
// Compile-time unrolled `MAX_M` (1 / 8 / 16) -> ZERO `bacc` stack spills! (~0.50 ms flat for 1..16 tokens!).
// Grid: ((unpadded_vocab + 511) / 512, 1, 1), TG = 128 (4 SIMDs).
template<int MAX_M>
static inline void ops_aff4_bh_u4nax_impl(device half *x_h,
                                          device const float *x_sum,
                                          device uchar *w_base,
                                          device const ushort *s_base,
                                          device const ushort *b_base,
                                          device uint *win_ids,
                                          device float *win_vals,
                                          device half *logits_f16,
                                          constant OpsBatchHeadParams &p,
                                          threadgroup float (&smem)[16 * 128],
                                          uint tgid, uint tid, uint lane, uint sg) {
    uint n = p.count;
    if (n == 0u || n > uint(MAX_M)) return;
    threadgroup float *tg_sc = smem;

    int K = int(p.cols);
    int G = K >> 6;
    int G4 = G >> 2;
    bool g_mod4 = ((G & 3) == 0);
    int m_len = int(n);
    constexpr int BM = 16, BN = 128, BK = 64, NSG = 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;
    using WPtr = typename tensor<device metal::uint4b_format, dextents<int, 2>, tensor_inline>::data_handle_type;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_h, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tW0 = tensor<device metal::uint4b_format, dextents<int, 2>, tensor_inline>(
        reinterpret_cast<WPtr>(w_base), dextents<int, 2>(BK, BN), array<int, 2>{1, K});
    auto tC = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(smem, extents<int, BN, BM>());

    device const ushort4 *sc4 = reinterpret_cast<device const ushort4 *>(s_base);
    device const ushort4 *bi4 = reinterpret_cast<device const ushort4 *>(b_base);

    float bv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    uint  bi[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    uint tile_start = tgid * 512u;
    int c = int(tid);

    for (uint sub = 0u; sub < 4u; ++sub) {
        uint n0 = tile_start + sub * 128u;
        if (n0 >= p.unpadded_vocab) break;
        int n_rem = int(min(128u, p.unpadded_vocab - n0));

        auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
        auto tmp = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

        float bacc[MAX_M];
        #pragma clang loop unroll(full)
        for (int r = 0; r < MAX_M; ++r) bacc[r] = 0.0f;

        for (int g = 0; g < G; g += 4) {
            int nsub = min(4, G - g);
            if (g_mod4 && c < n_rem) {
                ushort4 sv = sc4[ulong(n0 + uint(c)) * G4 + (g >> 2)];
                ushort4 bvv = bi4[ulong(n0 + uint(c)) * G4 + (g >> 2)];
                float b0 = unpack_bf16_1(bvv.x), b1 = unpack_bf16_1(bvv.y);
                float b2 = unpack_bf16_1(bvv.z), b3 = unpack_bf16_1(bvv.w);
                tg_sc[0 * BN + c] = unpack_bf16_1(sv.x);
                tg_sc[1 * BN + c] = unpack_bf16_1(sv.y);
                tg_sc[2 * BN + c] = unpack_bf16_1(sv.z);
                tg_sc[3 * BN + c] = unpack_bf16_1(sv.w);
                #pragma clang loop unroll(full)
                for (int r = 0; r < MAX_M; ++r) {
                    if (r < m_len) {
                        float4 xs = reinterpret_cast<device const float4 *>(x_sum + ulong(r) * G + g)[0];
                        bacc[r] = fma(xs.w, b3, fma(xs.z, b2, fma(xs.y, b1, fma(xs.x, b0, bacc[r]))));
                    }
                }
            } else if (c < n_rem) {
                for (int sg_i = 0; sg_i < 4; ++sg_i) {
                    if (sg_i < nsub) {
                        ulong idx = ulong(n0 + uint(c)) * G + uint(g + sg_i);
                        tg_sc[sg_i * BN + c] = unpack_bf16_1(s_base[idx]);
                        float bval = unpack_bf16_1(b_base[idx]);
                        #pragma clang loop unroll(full)
                        for (int r = 0; r < MAX_M; ++r) {
                            if (r < m_len) bacc[r] = fma(x_sum[ulong(r) * G + uint(g + sg_i)], bval, bacc[r]);
                        }
                    } else {
                        tg_sc[sg_i * BN + c] = 0.0f;
                    }
                }
            } else {
                tg_sc[0 * BN + c] = 0.0f; tg_sc[1 * BN + c] = 0.0f;
                tg_sc[2 * BN + c] = 0.0f; tg_sc[3 * BN + c] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int sg_i = 0; sg_i < nsub; ++sg_i) {
                int k_off = (g + sg_i) << 6;
                auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
                    x_h + ulong(k_off), dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
                auto tW = tensor<device metal::uint4b_format, dextents<int, 2>, tensor_inline>(
                    reinterpret_cast<WPtr>(w_base + ulong(n0) * (K >> 1) + ulong(k_off >> 1)),
                    dextents<int, 2>(BK, n_rem), array<int, 2>{1, K});
                op.run(tA, tW, tmp);
                threadgroup const float *scg = tg_sc + sg_i * BN;
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                    if (acc.is_valid_element(i)) {
                        auto coord = acc.get_multidimensional_index(i);
                        acc[i] = fma(tmp[i], scg[coord[0]], acc[i]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        acc.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (c < n_rem) {
            #pragma clang loop unroll(full)
            for (int r = 0; r < MAX_M; ++r) {
                if (r < m_len) {
                    float v = smem[r * BN + c] + bacc[r];
                    if (p.write_f16 != 0u) {
                        logits_f16[ulong(r) * p.unpadded_vocab + n0 + uint(c)] =
                            half(clamp(v, -65504.0f, 65504.0f));
                    } else {
                        smem[r * BN + c] = v;
                    }
                }
            }
        }
        if (p.write_f16 == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint s_i = 0u; s_i < 4u; ++s_i) {
                uint tk = sg + s_i * 4u;
                if (tk < n) {
                    #pragma clang loop unroll(full)
                    for (uint col_j = 0u; col_j < 4u; ++col_j) {
                        uint cc = lane + col_j * 32u;
                        if (int(cc) < n_rem) {
                            float v = smem[tk * 128u + cc];
                            if (p.logit_scale > 0.0f && p.logit_scale != 1.0f) v *= p.logit_scale;
                            if (p.softcap > 0.0f) v = ops_tanh(v / p.softcap) * p.softcap;
                            uint r_id = n0 + cc;
                            if (v > bv[s_i] || (v == bv[s_i] && r_id < bi[s_i])) { bv[s_i] = v; bi[s_i] = r_id; }
                        }
                    }
                }
            }
        }
        if (sub + 1u < 4u && n0 + 128u < p.unpadded_vocab) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (p.write_f16 != 0u) return;
    #pragma clang loop unroll(full)
    for (uint s_i = 0u; s_i < 4u; ++s_i) {
        uint tk = sg + s_i * 4u;
        if (tk < n) {
            float v = bv[s_i];
            uint id = bi[s_i];
            for (uint off = 16u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(v, off);
                uint oi = simd_shuffle_down(id, off);
                if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
            }
            if (lane == 0u) {
                win_vals[ulong(tk) * p.n_tiles + tgid] = v;
                win_ids[ulong(tk) * p.n_tiles + tgid] = id;
            }
        }
    }
}

kernel void ops_affine4_batch_head_nax_m1(device half *x_h [[buffer(0)]], device const float *x_sum [[buffer(1)]],
                                          device uchar *w_base [[buffer(2)]], device const ushort *s_base [[buffer(3)]],
                                          device const ushort *b_base [[buffer(4)]], device uint *win_ids [[buffer(5)]],
                                          device float *win_vals [[buffer(6)]], device half *logits_f16 [[buffer(7)]],
                                          constant OpsBatchHeadParams &p [[buffer(8)]],
                                          uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float smem[16 * 128];
    ops_aff4_bh_u4nax_impl<1>(x_h, x_sum, w_base, s_base, b_base, win_ids, win_vals, logits_f16, p, smem, tgid, tid, lane, sg);
}
kernel void ops_affine4_batch_head_nax_m8(device half *x_h [[buffer(0)]], device const float *x_sum [[buffer(1)]],
                                          device uchar *w_base [[buffer(2)]], device const ushort *s_base [[buffer(3)]],
                                          device const ushort *b_base [[buffer(4)]], device uint *win_ids [[buffer(5)]],
                                          device float *win_vals [[buffer(6)]], device half *logits_f16 [[buffer(7)]],
                                          constant OpsBatchHeadParams &p [[buffer(8)]],
                                          uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float smem[16 * 128];
    ops_aff4_bh_u4nax_impl<8>(x_h, x_sum, w_base, s_base, b_base, win_ids, win_vals, logits_f16, p, smem, tgid, tid, lane, sg);
}
kernel void ops_affine4_batch_head_nax(device half *x_h [[buffer(0)]], device const float *x_sum [[buffer(1)]],
                                       device uchar *w_base [[buffer(2)]], device const ushort *s_base [[buffer(3)]],
                                       device const ushort *b_base [[buffer(4)]], device uint *win_ids [[buffer(5)]],
                                       device float *win_vals [[buffer(6)]], device half *logits_f16 [[buffer(7)]],
                                       constant OpsBatchHeadParams &p [[buffer(8)]],
                                       uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float smem[16 * 128];
    ops_aff4_bh_u4nax_impl<16>(x_h, x_sum, w_base, s_base, b_base, win_ids, win_vals, logits_f16, p, smem, tgid, tid, lane, sg);
}
#endif

// Convert FP32 logits row to FP16 row (fallback for non-Affine4 checkpoints in batch LM head).
kernel void ops_f32_to_f16(device const float *src [[buffer(0)]],
                           device half *dst [[buffer(1)]],
                           constant uint &n [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = half(clamp(src[gid], -65504.0f, 65504.0f));
}

struct OpsDsparkStepParams {
    uint step;
    uint rank;
    uint hidden;
    uint unpadded_vocab;
    uint n_tiles;
    float softcap;
    uint pad0;
    uint pad1;
};

// Single-pass DSpark `rnn_hidden` Markov RNN step:
// Reads `prev_tok = tok_seq[step]`, computes `rnn_proj([state, markov_w1[prev_tok], draft_h[step], f_rnn]) + bias`,
// updates `state_out` and `latent_out` in ONE launch (0 intermediate concat buffer, 0 CPU sync!).
// Grid: (rank, 1, 1), TG = 128 (4 SIMDs).
kernel void ops_dspark_rnn_step(device const float *state_in [[buffer(0)]],
                                device const uint *tok_seq [[buffer(1)]],
                                device const ushort *markov_w1 [[buffer(2)]],
                                device const float *draft_h [[buffer(3)]],
                                device const float *f_rnn [[buffer(4)]],
                                device const ushort *rnn_w [[buffer(5)]],
                                device const float *rnn_b [[buffer(6)]],
                                device float *state_out [[buffer(7)]],
                                device float *latent_out [[buffer(8)]],
                                constant OpsDsparkStepParams &p [[buffer(9)]],
                                uint r [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[3][4];
    if (r >= p.rank) return;
    uint prev_tok = tok_seq[p.step];
    uint r4 = p.rank >> 2;
    uint h4 = p.hidden >> 2;
    uint cols = 2u * p.rank + 2u * p.hidden;
    uint cols4 = cols >> 2;

    device const float4 *st4 = reinterpret_cast<device const float4 *>(state_in);
    device const ushort4 *em4 = reinterpret_cast<device const ushort4 *>(markov_w1 + ulong(prev_tok) * p.rank);
    device const float4 *dh4 = reinterpret_cast<device const float4 *>(draft_h + ulong(p.step) * p.hidden);
    device const float4 *fr4 = reinterpret_cast<device const float4 *>(f_rnn);

    device const ushort4 *wg4 = reinterpret_cast<device const ushort4 *>(rnn_w + ulong(r) * cols);
    device const ushort4 *wc4 = reinterpret_cast<device const ushort4 *>(rnn_w + ulong(p.rank + r) * cols);
    device const ushort4 *wo4 = reinterpret_cast<device const ushort4 *>(rnn_w + ulong(2u * p.rank + r) * cols);

    float ag = 0.0f, ac = 0.0f, ao = 0.0f;
    uint b1 = r4;
    uint b2 = 2u * r4;
    uint b3 = b2 + h4;
    for (uint j = tid; j < cols4; j += 128u) {
        float4 xv;
        if (j < b1) {
            xv = (p.step == 0u) ? float4(0.0f) : st4[j];
        } else if (j < b2) {
            ushort4 e = em4[j - b1];
            xv = float4(unpack_bf16_1(e.x), unpack_bf16_1(e.y), unpack_bf16_1(e.z), unpack_bf16_1(e.w));
        } else if (j < b3) {
            xv = dh4[j - b2];
        } else {
            xv = fr4[j - b3];
        }
        ushort4 bg = wg4[j], bc = wc4[j], bo = wo4[j];
        ag += dot(float4(unpack_bf16_1(bg.x), unpack_bf16_1(bg.y), unpack_bf16_1(bg.z), unpack_bf16_1(bg.w)), xv);
        ac += dot(float4(unpack_bf16_1(bc.x), unpack_bf16_1(bc.y), unpack_bf16_1(bc.z), unpack_bf16_1(bc.w)), xv);
        ao += dot(float4(unpack_bf16_1(bo.x), unpack_bf16_1(bo.y), unpack_bf16_1(bo.z), unpack_bf16_1(bo.w)), xv);
    }
    ag = simd_sum(ag); ac = simd_sum(ac); ao = simd_sum(ao);
    if (lane == 0u) { sm[0][sg] = ag; sm[1][sg] = ac; sm[2][sg] = ao; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float g_raw = simd_sum(lane < 4u ? sm[0][lane] : 0.0f) + rnn_b[r];
        float c_raw = simd_sum(lane < 4u ? sm[1][lane] : 0.0f) + rnn_b[p.rank + r];
        float o_raw = simd_sum(lane < 4u ? sm[2][lane] : 0.0f) + rnn_b[2u * p.rank + r];
        if (lane == 0u) {
            float g = 1.0f / (1.0f + exp(-clamp(g_raw, -40.0f, 40.0f)));
            float st_prev = (p.step == 0u) ? 0.0f : state_in[r];
            state_out[r] = g * st_prev + (1.0f - g) * ops_tanh(c_raw);
            latent_out[r] = ops_tanh(o_raw);
        }
    }
}

// Fused DSpark folded-head INT8 GEMV + base_logits + fold_bias + softcap + tile argmax!
// Reads `latent[rank]` ONCE into 512B half SRAM across 512 vocab rows/TG (8 SIMDs x 32 pairs of 2 rows).
// Grid: ((unpadded_vocab + 511) / 512, 1, 1), TG = 256 (8 SIMDs).
kernel void ops_dspark_fold_argmax(device const half *base_logits [[buffer(0)]],
                                   device const float *latent [[buffer(1)]],
                                   device const char *fold_w [[buffer(2)]],
                                   device const float *fold_scale [[buffer(3)]],
                                   device const float *fold_bias [[buffer(4)]],
                                   device uint *win_ids [[buffer(5)]],
                                   device float *win_vals [[buffer(6)]],
                                   constant OpsDsparkStepParams &p [[buffer(7)]],
                                   uint tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half lat_tg[512];
    threadgroup float sm_v[8];
    threadgroup uint sm_i[8];
    if (p.rank > 512u || (p.rank & 3u) != 0u) return;
    if (tid < p.rank) lat_tg[tid] = half(latent[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r4 = p.rank >> 2;
    threadgroup half4 *lh4 = reinterpret_cast<threadgroup half4 *>(lat_tg);
    device const char4 *fw4 = reinterpret_cast<device const char4 *>(fold_w);
    device const half *bl = base_logits + ulong(p.step) * p.unpadded_vocab;

    uint tile_start = tgid * 512u;
    float best_v = -1e30f;
    uint best_i = 0xFFFFFFFFu;
    if (r4 <= 16u) {
        // 100% SIMD utilization for rank <= 64 (16 contiguous lanes/row = 64B coalesced reads, 2 rows/SIMD/iter!).
        uint sub_sg = lane >> 4;
        uint sub_lane = lane & 15u;
        for (uint iter = 0u; iter < 32u; ++iter) {
            uint r = tile_start + iter * 16u + sg * 2u + sub_sg;
            float d = 0.0f;
            if (r < p.unpadded_vocab && sub_lane < r4) {
                d = float(dot(half4(fw4[ulong(r) * r4 + sub_lane]), lh4[sub_lane]));
            }
            d += simd_shuffle_xor(d, 8u);
            d += simd_shuffle_xor(d, 4u);
            d += simd_shuffle_xor(d, 2u);
            d += simd_shuffle_xor(d, 1u);
            if (sub_lane == 0u && r < p.unpadded_vocab) {
                float v = float(bl[r]) + fold_bias[r] + d * fold_scale[r];
                if (p.softcap > 0.0f) v = ops_tanh(v / p.softcap) * p.softcap;
                if (v > best_v || (v == best_v && r < best_i)) { best_v = v; best_i = r; }
            }
        }
        // Merge the 2 half-SIMDs (lane 0 and lane 16) within each SIMD before TG reduce!
        float ov = simd_shuffle_xor(best_v, 16u);
        uint oi = simd_shuffle_xor(best_i, 16u);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    } else {
        for (uint pair = 0u; pair < 32u; ++pair) {
            uint r0 = tile_start + pair * 16u + sg * 2u;
            uint r1 = r0 + 1u;
            if (r0 >= p.unpadded_vocab) break;
            bool v1 = r1 < p.unpadded_vocab;
            device const char4 *w0 = fw4 + ulong(r0) * r4;
            device const char4 *w1 = v1 ? (fw4 + ulong(r1) * r4) : w0;
            float d0 = 0.0f, d1 = 0.0f;
            for (uint j = lane; j < r4; j += 32u) {
                half4 lv = lh4[j];
                d0 += float(dot(half4(w0[j]), lv));
                if (v1) d1 += float(dot(half4(w1[j]), lv));
            }
            float a0 = simd_sum(d0);
            float a1 = v1 ? simd_sum(d1) : 0.0f;
            if (lane == 0u) {
                float v0 = float(bl[r0]) + fold_bias[r0] + a0 * fold_scale[r0];
                if (p.softcap > 0.0f) v0 = ops_tanh(v0 / p.softcap) * p.softcap;
                if (v0 > best_v || (v0 == best_v && r0 < best_i)) { best_v = v0; best_i = r0; }
                if (v1) {
                    float vv1 = float(bl[r1]) + fold_bias[r1] + a1 * fold_scale[r1];
                    if (p.softcap > 0.0f) vv1 = ops_tanh(vv1 / p.softcap) * p.softcap;
                    if (vv1 > best_v || (vv1 == best_v && r1 < best_i)) { best_v = vv1; best_i = r1; }
                }
            }
        }
    }
    if (lane == 0u) { sm_v[sg] = best_v; sm_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sm_v[lane] : -1e30f;
        uint id = (lane < 8u) ? sm_i[lane] : 0xFFFFFFFFu;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            uint oi = simd_shuffle_down(id, off);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (lane == 0u) {
            win_vals[tgid] = v;
            win_ids[tgid] = id;
        }
    }
}

// Single-TG tile argmax finalizer: writes winning token ID into `tok_seq[p.step + 1]` on GPU!
kernel void ops_argmax_reduce_to_tok(device const uint *win_ids [[buffer(0)]],
                                     device const float *win_vals [[buffer(1)]],
                                     device uint *tok_seq [[buffer(2)]],
                                     constant OpsDsparkStepParams &p [[buffer(3)]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm_v[8];
    threadgroup uint sm_i[8];
    float best_v = -1e30f;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = tid; i < p.n_tiles; i += 256u) {
        float v = win_vals[i];
        uint id = win_ids[i];
        if (v > best_v || (v == best_v && id < best_i)) { best_v = v; best_i = id; }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { sm_v[sg] = best_v; sm_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sm_v[lane] : -1e30f;
        uint id = (lane < 8u) ? sm_i[lane] : 0xFFFFFFFFu;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            uint oi = simd_shuffle_down(id, off);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (lane == 0u) tok_seq[p.step + 1u] = id;
    }
}
