// Generic, model-agnostic Metal compute primitives for single-command-buffer
// execution across plug-in model architectures. All kernels honor a shared
// `stop` flag so an MoE resident-cache miss aborts cleanly without corrupting state.

constant uint PRIM_FLAG_BF16_ROUND     = 1u << 0;
constant uint PRIM_FLAG_HAS_RESIDUAL   = 1u << 1;
constant uint PRIM_FLAG_RES_BF16_ROUND = 1u << 2;
constant uint PRIM_FLAG_WRITE_F16      = 1u << 3;
constant uint PRIM_FLAG_GATE_ROUND_IN  = 1u << 4;

inline float prim_bf16(float x) { return float(bfloat(x)); }
inline float prim_maybe_bf16(float x, uint flags) { return (flags & PRIM_FLAG_BF16_ROUND) ? prim_bf16(x) : x; }
inline float4 prim_bf16_4(float4 x) { return float4(bfloat4(x)); }
inline float4 prim_maybe_bf16_4(float4 x, uint flags) { return (flags & PRIM_FLAG_BF16_ROUND) ? prim_bf16_4(x) : x; }
inline float prim_sigmoid(float x) { return x >= 0.0f ? (1.0f / (1.0f + exp(-x))) : (exp(x) / (1.0f + exp(x))); }
inline float4 prim_sigmoid_4(float4 x) {
    return float4(prim_sigmoid(x.x), prim_sigmoid(x.y), prim_sigmoid(x.z), prim_sigmoid(x.w));
}
inline float prim_softcap(float x, float beta) { return beta * tanh(x / beta); }
inline float4 prim_softcap_4(float4 x, float beta) { return beta * tanh(x / beta); }
inline float prim_situ(float x, float beta) { return prim_softcap(x, beta) * prim_sigmoid(x); }

inline float prim_tg_sum(float v, threadgroup float *partials, uint lane, uint sg, uint tg_size) {
    v = simd_sum(v);
    if (lane == 0u) partials[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsgs = (tg_size + 31u) >> 5;
    if (sg == 0u) {
        float t = simd_sum((lane < nsgs) ? partials[lane] : 0.0f);
        if (lane == 0u) partials[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return partials[0];
}

// 1. Generic RMSNorm (unweighted / weighted / unit-offset, optional residual add & bf16)
struct PrimRmsNormParams {
    uint rows, dim, w_stride, n_slices, mode, flags;
    float eps, scale_mul;
};

kernel void prim_rms_norm(constant PrimRmsNormParams &p [[buffer(0)]],
                          device const float *x [[buffer(1)]],
                          device const float *res_in [[buffer(2)]],
                          device const float *weight [[buffer(3)]],
                          device float *out [[buffer(4)]],
                          device float *res_out [[buffer(5)]],
                          device half *out_f16 [[buffer(6)]],
                          device const uint *stop [[buffer(7)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint tg_size [[threads_per_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop || row >= p.rows) return;
    threadgroup float partials[8];
    ulong base = ulong(row) * p.dim;
    bool has_res = (p.flags & PRIM_FLAG_HAS_RESIDUAL) != 0u;
    bool res_bf16 = (p.flags & PRIM_FLAG_RES_BF16_ROUND) != 0u;
    bool write_f16 = (p.flags & PRIM_FLAG_WRITE_F16) != 0u;
    ulong w_base = (p.w_stride && p.n_slices) ? ulong(row % p.n_slices) * p.w_stride : 0ul;

    if (((p.dim | p.w_stride) & 3u) == 0u) {
        uint n4 = p.dim >> 2;
        device const float4 *x4 = reinterpret_cast<device const float4 *>(x + base);
        device const float4 *ri4 = reinterpret_cast<device const float4 *>(res_in + base);
        device const float4 *w4 = reinterpret_cast<device const float4 *>(weight + w_base);
        device float4 *o4 = reinterpret_cast<device float4 *>(out + base);
        device float4 *ro4 = reinterpret_cast<device float4 *>(res_out + base);
        device half4 *of16_4 = reinterpret_cast<device half4 *>(out_f16 + base);

        float ss = 0.0f;
        for (uint i = tid; i < n4; i += tg_size) {
            float4 v = x4[i];
            if (has_res) {
                v += ri4[i];
                if (res_bf16) v = prim_bf16_4(v);
                ro4[i] = v;
            }
            ss += dot(v, v);
        }
        float inv = rsqrt(prim_tg_sum(ss, partials, lane, sg, tg_size) / float(p.dim) + p.eps);
        for (uint i = tid; i < n4; i += tg_size) {
            float4 y = (has_res ? ro4[i] : x4[i]) * inv;
            if (p.mode == 1u) y *= w4[i];
            else if (p.mode == 2u) y *= (1.0f + w4[i]);
            y = prim_maybe_bf16_4(y * p.scale_mul, p.flags);
            o4[i] = y;
            if (write_f16) of16_4[i] = half4(clamp(y, -65504.0f, 65504.0f));
        }
        return;
    }

    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = x[base + i];
        if (has_res) {
            v += res_in[base + i];
            if (res_bf16) v = prim_bf16(v);
            res_out[base + i] = v;
        }
        ss = fma(v, v, ss);
    }
    float inv = rsqrt(prim_tg_sum(ss, partials, lane, sg, tg_size) / float(p.dim) + p.eps);

    for (uint i = tid; i < p.dim; i += tg_size) {
        float y = (has_res ? res_out[base + i] : x[base + i]) * inv;
        if (p.mode == 1u) y *= weight[w_base + i];
        else if (p.mode == 2u) y *= (1.0f + weight[w_base + i]);
        y = prim_maybe_bf16(y * p.scale_mul, p.flags);
        out[base + i] = y;
        if (write_f16) out_f16[base + i] = half(clamp(y, -65504.0f, 65504.0f));
    }
}

// 2. Generic Elementwise Vector Op (float4 fast path when p.pad0 != 0)
struct PrimVecParams {
    uint count, op, flags;
    float p0, p1;
    uint pad0;
};

kernel void prim_vec_op(constant PrimVecParams &p [[buffer(0)]],
                        device const float *a [[buffer(1)]],
                        device const float *b [[buffer(2)]],
                        device const float *c [[buffer(3)]],
                        device const float *d [[buffer(4)]],
                        device float *dst [[buffer(5)]],
                        device half *dst_f16 [[buffer(6)]],
                        device const uint *stop [[buffer(7)]],
                        uint gid [[thread_position_in_grid]]) {
    if (*stop) return;
    if (p.pad0 != 0u) {
        if (gid >= (p.count >> 2)) return;
        device const float4 *a4 = reinterpret_cast<device const float4 *>(a);
        if (p.op == 7u) {
            reinterpret_cast<device half4 *>(dst_f16)[gid] = half4(clamp(a4[gid], -65504.0f, 65504.0f));
            return;
        }
        device const float4 *b4 = reinterpret_cast<device const float4 *>(b);
        device const float4 *c4 = reinterpret_cast<device const float4 *>(c);
        device const float4 *d4 = reinterpret_cast<device const float4 *>(d);
        float4 out_v = float4(0.0f);
        switch (p.op) {
            case 0u: out_v = prim_maybe_bf16_4(a4[gid], p.flags); break;
            case 1u: out_v = prim_maybe_bf16_4(a4[gid] + b4[gid], p.flags); break;
            case 2u: {
                float4 av = (p.flags & PRIM_FLAG_GATE_ROUND_IN) ? prim_bf16_4(a4[gid]) : a4[gid];
                out_v = prim_maybe_bf16_4(av * prim_sigmoid_4(b4[gid]), p.flags);
                break;
            }
            case 3u: {
                float4 av = a4[gid];
                out_v = prim_maybe_bf16_4((av * prim_sigmoid_4(av)) * b4[gid], p.flags);
                break;
            }
            case 4u: {
                float4 v = a4[gid] * p.p0;
                out_v = prim_maybe_bf16_4(p.p1 > 0.0f ? prim_softcap_4(v, p.p1) : v, p.flags);
                break;
            }
            case 5u:
                out_v = prim_maybe_bf16_4((1.0f - tanh(c4[gid])) * a4[gid] + tanh(d4[gid]) * b4[gid], p.flags);
                break;
            default: break;
        }
        reinterpret_cast<device float4 *>(dst)[gid] = out_v;
        return;
    }
    if (gid >= p.count) return;
    if (p.op == 7u) {
        dst_f16[gid] = half(clamp(a[gid], -65504.0f, 65504.0f));
        return;
    }
    float out_v = 0.0f;
    switch (p.op) {
        case 0u: out_v = prim_maybe_bf16(a[gid], p.flags); break;
        case 1u: out_v = prim_maybe_bf16(a[gid] + b[gid], p.flags); break;
        case 2u: {
            float av = (p.flags & PRIM_FLAG_GATE_ROUND_IN) ? prim_bf16(a[gid]) : a[gid];
            out_v = prim_maybe_bf16(av * prim_sigmoid(b[gid]), p.flags);
            break;
        }
        case 3u: {
            float av = a[gid];
            out_v = prim_maybe_bf16((av * prim_sigmoid(av)) * b[gid], p.flags);
            break;
        }
        case 4u: {
            float v = a[gid] * p.p0;
            out_v = prim_maybe_bf16(p.p1 > 0.0f ? prim_softcap(v, p.p1) : v, p.flags);
            break;
        }
        case 5u:
            out_v = prim_maybe_bf16((1.0f - tanh(c[gid])) * a[gid] + tanh(d[gid]) * b[gid], p.flags);
            break;
        default: break; // 6 = zero
    }
    dst[gid] = out_v;
}

// 3. Per-Slice Scaled L2 Clip + Optional Positional Log-Scale
struct PrimL2ClipParams {
    uint tokens, n_heads, slice_dim, has_scale, base_pos, flags;
    float threshold, log_n_floor, log_alpha;
    uint pad0;
};

kernel void prim_l2_clip(constant PrimL2ClipParams &p [[buffer(0)]],
                         device float *x [[buffer(1)]],
                         device const float *scale [[buffer(2)]],
                         device const uint *stop [[buffer(3)]],
                         uint2 tgid [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint2 tg_dims [[threads_per_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    uint head = tgid.x, tok = tgid.y, tg_size = tg_dims.x;
    if (*stop || head >= p.n_heads || tok >= p.tokens) return;
    threadgroup float partials[8];
    uint dim = p.slice_dim;
    ulong base = (ulong(tok) * p.n_heads + head) * dim, s_base = ulong(head) * dim;
    float tau = p.log_n_floor > 0.0f
        ? (1.0f + p.log_alpha * log(max(float(p.base_pos + tok + 1u) / p.log_n_floor, 1.0f))) : 1.0f;

    if ((dim & 3u) == 0u) {
        uint n4 = dim >> 2;
        device float4 *x4 = reinterpret_cast<device float4 *>(x + base);
        device const float4 *sc4 = reinterpret_cast<device const float4 *>(scale + s_base);
        float ss = 0.0f;
        for (uint i = tid; i < n4; i += tg_size) {
            float4 v = p.has_scale ? (x4[i] * sc4[i]) : x4[i];
            x4[i] = v;
            ss += dot(v, v);
        }
        float factor = min(1.0f, p.threshold / (sqrt(prim_tg_sum(ss, partials, lane, sg, tg_size)) + 1e-6f));
        for (uint i = tid; i < n4; i += tg_size) {
            float4 v = prim_maybe_bf16_4(x4[i] * factor, p.flags);
            if (tau != 1.0f) v = prim_maybe_bf16_4(v * tau, p.flags);
            x4[i] = v;
        }
        return;
    }

    float ss = 0.0f;
    for (uint i = tid; i < dim; i += tg_size) {
        float v = p.has_scale ? (x[base + i] * scale[s_base + i]) : x[base + i];
        x[base + i] = v;
        ss = fma(v, v, ss);
    }
    float factor = min(1.0f, p.threshold / (sqrt(prim_tg_sum(ss, partials, lane, sg, tg_size)) + 1e-6f));

    for (uint i = tid; i < dim; i += tg_size) {
        float v = prim_maybe_bf16(x[base + i] * factor, p.flags);
        if (tau != 1.0f) v = prim_maybe_bf16(v * tau, p.flags);
        x[base + i] = v;
    }
}

// 4. NeoX Half-Split Rotary Position Embedding (in-place)
struct PrimRopeParams {
    uint tokens, n_heads, head_dim, base_pos, flags;
    float theta;
};

kernel void prim_rope_neox(constant PrimRopeParams &p [[buffer(0)]],
                           device float *x [[buffer(1)]],
                           device const uint *stop [[buffer(2)]],
                           uint2 tgid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint2 tg_dims [[threads_per_threadgroup]]) {
    uint head = tgid.x, tok = tgid.y;
    if (*stop || head >= p.n_heads || tok >= p.tokens) return;
    uint half_d = p.head_dim >> 1;
    ulong base = (ulong(tok) * p.n_heads + head) * p.head_dim;
    float pos_f = float(p.base_pos + tok), inv_dim = 1.0f / float(p.head_dim);

    for (uint i = tid; i < half_d; i += tg_dims.x) {
        float x0 = x[base + i], x1 = x[base + i + half_d];
        if (p.theta > 0.0f) {
            float angle = pos_f * pow(p.theta, -float(2u * i) * inv_dim);
            float s = sin(angle), c = cos(angle);
            float r0 = x0 * c - x1 * s;
            x1 = x1 * c + x0 * s;
            x0 = r0;
        }
        x[base + i] = prim_maybe_bf16(x0, p.flags);
        x[base + i + half_d] = prim_maybe_bf16(x1, p.flags);
    }
}

// 5. Static & Dynamic Causal Depthwise Conv1d over Idempotent Ring
struct PrimConvParams {
    uint tokens, channels, kernel_size, num_heads, base_pos, is_dynamic, flags, ring_slots;
};

kernel void prim_causal_conv1d(constant PrimConvParams &p [[buffer(0)]],
                               device float *x [[buffer(1)]],
                               device const float *weight [[buffer(2)]],
                               device const float *dyn_w [[buffer(3)]],
                               device float *ring [[buffer(4)]],
                               device const uint *stop [[buffer(5)]],
                               uint ch [[thread_position_in_grid]]) {
    if (*stop || ch >= p.channels) return;
    uint k = p.kernel_size, c = p.channels;
    uint slots = (p.ring_slots > k) ? p.ring_slots : (k + 1u);
    float hist[8];
    for (uint lag = 1u; lag < k; ++lag) {
        hist[lag] = (p.base_pos >= lag) ? ring[ulong((p.base_pos - lag) % slots) * c + ch] : 0.0f;
    }

    float inv_scale = rsqrt(float(p.is_dynamic ? (2u * k + 1u) : (k + 1u)));
    uint head = p.is_dynamic ? (ch / (c / p.num_heads)) : 0u;
    device const float *w_stat = weight + ulong(ch) * k;

    for (uint t = 0u; t < p.tokens; ++t) {
        float cur = x[ulong(t) * c + ch];
        float acc;
        if (!p.is_dynamic) {
            acc = cur * w_stat[k - 1u];
            for (uint lag = 1u; lag < k; ++lag) acc = fma(hist[lag], w_stat[k - 1u - lag], acc);
        } else {
            device const float *dw = dyn_w + (ulong(t) * p.num_heads + head) * k;
            acc = cur * (weight[ch] + dw[0]);
            for (uint lag = 1u; lag < k; ++lag) acc = fma(hist[lag], weight[ulong(lag) * c + ch] + dw[lag], acc);
        }
        ring[ulong((p.base_pos + t) % slots) * c + ch] = cur;
        for (uint lag = k - 1u; lag >= 2u; --lag) hist[lag] = hist[lag - 1u];
        if (k > 1u) hist[1] = cur;
        x[ulong(t) * c + ch] = prim_maybe_bf16((acc + cur) * inv_scale, p.flags);
    }
}

// 6. Block Attention Residuals (1..4 queries over n_blocks + partial, 2-pass)
struct PrimAttnResParams {
    uint tokens, dim, n_blocks, n_queries, block_stride, out_q_stride;
    float eps;
    uint pad0;
};

kernel void prim_block_attn_res(constant PrimAttnResParams &p [[buffer(0)]],
                                device const float *blocks [[buffer(1)]],
                                device const float *partial [[buffer(2)]],
                                device const float *queries [[buffer(3)]],
                                device float *out [[buffer(4)]],
                                device const uint *stop [[buffer(5)]],
                                uint tok [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint tg_size [[threads_per_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop || tok >= p.tokens) return;
    uint dim = p.dim, n_src = p.n_blocks + 1u, nq = p.n_queries, nsgs = (tg_size + 31u) >> 5;
    threadgroup float tg_ss[12][8], tg_dot[4][12][8], w_eff[4][12];

    bool vec4 = ((dim | p.block_stride | p.out_q_stride) & 3u) == 0u;
    uint n4 = dim >> 2;
    for (uint s = 0u; s < n_src; ++s) {
        device const float *src = (s < p.n_blocks)
            ? (blocks + ulong(s) * p.block_stride + ulong(tok) * dim)
            : (partial + ulong(tok) * dim);
        float ss = 0.0f, d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (vec4) {
            device const float4 *src4 = reinterpret_cast<device const float4 *>(src);
            device const float4 *q4 = reinterpret_cast<device const float4 *>(queries);
            for (uint i = tid; i < n4; i += tg_size) {
                float4 v = src4[i];
                ss += dot(v, v);
                for (uint q = 0u; q < nq; ++q) d[q] += dot(q4[ulong(q) * n4 + i], v);
            }
        } else {
            for (uint i = tid; i < dim; i += tg_size) {
                float v = src[i];
                ss = fma(v, v, ss);
                for (uint q = 0u; q < nq; ++q) d[q] = fma(queries[ulong(q) * dim + i], v, d[q]);
            }
        }
        ss = simd_sum(ss);
        for (uint q = 0u; q < nq; ++q) d[q] = simd_sum(d[q]);
        if (lane == 0u) {
            tg_ss[s][sg] = ss;
            for (uint q = 0u; q < nq; ++q) tg_dot[q][s][sg] = d[q];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float inv_sqrt_d = rsqrt(float(dim)), inv_rms[12];
        for (uint s = 0u; s < n_src; ++s) {
            float ss = 0.0f;
            for (uint g = 0u; g < nsgs; ++g) ss += tg_ss[s][g];
            inv_rms[s] = rsqrt(ss / float(dim) + p.eps);
        }
        for (uint q = 0u; q < nq; ++q) {
            float sc[12], mx = -INFINITY, sum_e = 0.0f;
            for (uint s = 0u; s < n_src; ++s) {
                float dp = 0.0f;
                for (uint g = 0u; g < nsgs; ++g) dp += tg_dot[q][s][g];
                sc[s] = dp * inv_rms[s] * inv_sqrt_d;
                mx = max(mx, sc[s]);
            }
            for (uint s = 0u; s < n_src; ++s) { sc[s] = exp(sc[s] - mx); sum_e += sc[s]; }
            float inv_sum = 1.0f / sum_e;
            for (uint s = 0u; s < n_src; ++s) w_eff[q][s] = sc[s] * inv_sum * inv_rms[s];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (vec4) {
        uint out_q4 = p.out_q_stride >> 2;
        device float4 *out4 = reinterpret_cast<device float4 *>(out);
        for (uint i = tid; i < n4; i += tg_size) {
            float4 a[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
            for (uint s = 0u; s < n_src; ++s) {
                device const float *src = (s < p.n_blocks)
                    ? (blocks + ulong(s) * p.block_stride + ulong(tok) * dim)
                    : (partial + ulong(tok) * dim);
                float4 v = reinterpret_cast<device const float4 *>(src)[i];
                for (uint q = 0u; q < nq; ++q) a[q] = fma(w_eff[q][s], v, a[q]);
            }
            for (uint q = 0u; q < nq; ++q) out4[ulong(q) * out_q4 + ulong(tok) * n4 + i] = a[q];
        }
    } else {
        for (uint i = tid; i < dim; i += tg_size) {
            float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint s = 0u; s < n_src; ++s) {
                device const float *src = (s < p.n_blocks)
                    ? (blocks + ulong(s) * p.block_stride + ulong(tok) * dim)
                    : (partial + ulong(tok) * dim);
                float v = src[i];
                for (uint q = 0u; q < nq; ++q) a[q] = fma(w_eff[q][s], v, a[q]);
            }
            for (uint q = 0u; q < nq; ++q) out[ulong(q) * p.out_q_stride + ulong(tok) * dim + i] = a[q];
        }
    }
}

// 7. Generic GQA KV Cache Write + Vectorized GQA-Grouped & Split-KV Online FlashAttention
constant uint PRIM_GQA_HPT     [[function_constant(10)]];
constant bool PRIM_GQA_KV_FP16 [[function_constant(11)]];
constant uint PRIM_GQA_NC4     [[function_constant(12)]];

struct PrimGqaParams {
    uint tokens, num_heads, num_kv_heads, head_dim, base_pos, sliding_window;
    uint kv_cap, kv_fp16, d_rel, rel_extent, has_sink, has_gate, flags;
    float attn_scale;
};

struct PrimGqaSplitParams {
    PrimGqaParams base;
    uint n_splits;
    uint split_stride;
};

kernel void prim_kv_write(constant PrimGqaParams &p [[buffer(0)]],
                          device const float *k_in [[buffer(1)]],
                          device const float *v_in [[buffer(2)]],
                          device uchar *kv_buf [[buffer(3)]],
                          device const uint *stop [[buffer(4)]],
                          uint2 tgid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint2 tg_dims [[threads_per_threadgroup]]) {
    uint kh = tgid.x, tok = tgid.y;
    if (*stop || kh >= p.num_kv_heads || tok >= p.tokens) return;
    uint kv_dim = p.num_kv_heads * p.head_dim, pos = p.base_pos + tok;
    // Ring modulo `kv_cap` (>= sliding_window + max_tile) avoids batched tile collisions.
    uint slot = p.sliding_window ? (pos % p.kv_cap) : pos;
    ulong src_off = ulong(tok) * kv_dim + ulong(kh) * p.head_dim;
    ulong plane = ulong(p.kv_cap) * kv_dim, dst_off = ulong(slot) * kv_dim + ulong(kh) * p.head_dim;

    if ((p.head_dim & 3u) == 0u) {
        uint n4 = p.head_dim >> 2;
        device const float4 *k4 = reinterpret_cast<device const float4 *>(k_in + src_off);
        device const float4 *v4 = reinterpret_cast<device const float4 *>(v_in + src_off);
        if (p.kv_fp16) {
            device half4 *kh_p = reinterpret_cast<device half4 *>(reinterpret_cast<device half *>(kv_buf) + dst_off);
            device half4 *vh_p = reinterpret_cast<device half4 *>(reinterpret_cast<device half *>(kv_buf) + dst_off + plane);
            for (uint d = tid; d < n4; d += tg_dims.x) {
                kh_p[d] = half4(clamp(k4[d], -65504.0f, 65504.0f));
                vh_p[d] = half4(clamp(v4[d], -65504.0f, 65504.0f));
            }
        } else {
            device float4 *kf_p = reinterpret_cast<device float4 *>(reinterpret_cast<device float *>(kv_buf) + dst_off);
            device float4 *vf_p = reinterpret_cast<device float4 *>(reinterpret_cast<device float *>(kv_buf) + dst_off + plane);
            for (uint d = tid; d < n4; d += tg_dims.x) {
                kf_p[d] = k4[d];
                vf_p[d] = v4[d];
            }
        }
        return;
    }

    if (p.kv_fp16) {
        device half *kh_p = reinterpret_cast<device half *>(kv_buf) + dst_off;
        device half *vh_p = kh_p + plane;
        for (uint d = tid; d < p.head_dim; d += tg_dims.x) {
            kh_p[d] = half(clamp(k_in[src_off + d], -65504.0f, 65504.0f));
            vh_p[d] = half(clamp(v_in[src_off + d], -65504.0f, 65504.0f));
        }
    } else {
        device float *kf_p = reinterpret_cast<device float *>(kv_buf) + dst_off;
        device float *vf_p = kf_p + plane;
        for (uint d = tid; d < p.head_dim; d += tg_dims.x) {
            kf_p[d] = k_in[src_off + d];
            vf_p[d] = v_in[src_off + d];
        }
    }
}

template <bool IS_SPLIT>
inline void prim_gqa_vec_core(constant PrimGqaParams &p,
                              uint n_splits, uint split_stride,
                              device const float *q_in,
                              device const uchar *kv_buf,
                              device const float *rel_states,
                              device const float *rel_proj_t,
                              device const float *sinks,
                              device const float *gate,
                              device float *dst_buf,
                              device const uint *stop,
                              threadgroup float *tg_m,
                              threadgroup float *tg_l,
                              threadgroup float (*tg_acc)[260],
                              uint3 tgid, uint tid, uint lane, uint sg) {
    uint h0 = tgid.x * PRIM_GQA_HPT, tok = tgid.y, split = IS_SPLIT ? tgid.z : 0u;
    if (*stop || h0 >= p.num_heads || tok >= p.tokens) return;
    uint hd = p.head_dim, n_v4 = hd >> 2, kv_dim4 = (p.num_kv_heads * hd) >> 2;
    uint kh = h0 / (p.num_heads / p.num_kv_heads), pos = p.base_pos + tok;
    uint win_start = (p.sliding_window && pos + 1u > p.sliding_window) ? (pos + 1u - p.sliding_window) : 0u;
    uint n_kv = (pos + 1u) - win_start;

    uint k_start = 0u, k_end = n_kv;
    if constexpr (IS_SPLIT) {
        uint chunk = (n_kv + n_splits - 1u) / n_splits;
        k_start = min(split * chunk, n_kv);
        k_end = min(k_start + chunk, n_kv);
        if (k_start >= k_end) {
            if (tid == 0u) {
                #pragma clang loop unroll(full)
                for (uint q = 0u; q < PRIM_GQA_HPT; ++q) {
                    ulong po = ((ulong(tok) * p.num_heads + (h0 + q)) * n_splits + split) * split_stride;
                    dst_buf[po] = -INFINITY;
                    dst_buf[po + 1u] = 0.0f;
                }
            }
            return;
        }
    }

    device const float4 *q4_in = reinterpret_cast<device const float4 *>(q_in);
    float4 q_reg[4][2], acc[4][2];
    float r_reg[4], m_sg[4], l_sg[4];
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < PRIM_GQA_HPT; ++q) {
        ulong q_off4 = (ulong(tok) * p.num_heads + (h0 + q)) * n_v4;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < PRIM_GQA_NC4; ++c) {
            uint vi = lane + c * 32u;
            q_reg[q][c] = (vi < n_v4) ? q4_in[q_off4 + vi] : float4(0.0f);
            acc[q][c] = float4(0.0f);
        }
        r_reg[q] = (p.d_rel && lane < p.d_rel)
            ? rel_states[(ulong(tok) * p.num_heads + (h0 + q)) * p.d_rel + lane] : 0.0f;
        m_sg[q] = -INFINITY;
        l_sg[q] = 0.0f;
    }

    ulong plane4 = ulong(p.kv_cap) * kv_dim4;
    device const half4 *kh4 = reinterpret_cast<device const half4 *>(kv_buf);
    device const half4 *vh4 = kh4 + plane4;
    device const float4 *kf4 = reinterpret_cast<device const float4 *>(kv_buf);
    device const float4 *vf4 = kf4 + plane4;

    for (uint idx = k_start + sg; idx < k_end; idx += 4u) {
        uint t = win_start + idx;
        ulong kv_off4 = ulong(p.sliding_window ? (t % p.kv_cap) : t) * kv_dim4 + ulong(kh) * n_v4;
        float4 k_cur[2], v_cur[2];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < PRIM_GQA_NC4; ++c) {
            uint vi = lane + c * 32u;
            if (vi < n_v4) {
                if (PRIM_GQA_KV_FP16) {
                    k_cur[c] = float4(kh4[kv_off4 + vi]);
                    v_cur[c] = float4(vh4[kv_off4 + vi]);
                } else {
                    k_cur[c] = kf4[kv_off4 + vi];
                    v_cur[c] = vf4[kv_off4 + vi];
                }
            } else {
                k_cur[c] = float4(0.0f);
                v_cur[c] = float4(0.0f);
            }
        }
        bool has_rel = (p.d_rel != 0u) && ((pos - t) < p.rel_extent);
        uint dist = pos - t;
        float rp = (has_rel && p.d_rel <= 32u && lane < p.d_rel)
            ? rel_proj_t[ulong(dist) * p.d_rel + lane] : 0.0f;

        #pragma clang loop unroll(full)
        for (uint q = 0u; q < PRIM_GQA_HPT; ++q) {
            float qk = 0.0f;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < PRIM_GQA_NC4; ++c) {
                qk += dot(q_reg[q][c], k_cur[c]);
            }
            float score = simd_sum(qk) * p.attn_scale;
            if (has_rel) {
                float rb = 0.0f;
                if (p.d_rel <= 32u) {
                    rb = r_reg[q] * rp;
                } else {
                    ulong ro = (ulong(tok) * p.num_heads + (h0 + q)) * p.d_rel;
                    for (uint ri = lane; ri < p.d_rel; ri += 32u) {
                        rb = fma(rel_states[ro + ri], rel_proj_t[ulong(dist) * p.d_rel + ri], rb);
                    }
                }
                score += simd_sum(rb);
            }
            float new_m = max(m_sg[q], score);
            float alpha = (m_sg[q] == -INFINITY) ? 0.0f : fast::exp(m_sg[q] - new_m);
            float beta = fast::exp(score - new_m);
            l_sg[q] = l_sg[q] * alpha + beta;
            m_sg[q] = new_m;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < PRIM_GQA_NC4; ++c) {
                acc[q][c] = fma(acc[q][c], alpha, beta * v_cur[c]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint q = 0u; q < PRIM_GQA_HPT; ++q) {
        if (q > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) { tg_m[sg] = m_sg[q]; tg_l[sg] = l_sg[q]; }
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < PRIM_GQA_NC4; ++c) {
            uint vi = lane + c * 32u;
            if (vi < n_v4) {
                uint d = vi << 2;
                tg_acc[sg][d + 0u] = acc[q][c].x;
                tg_acc[sg][d + 1u] = acc[q][c].y;
                tg_acc[sg][d + 2u] = acc[q][c].z;
                tg_acc[sg][d + 3u] = acc[q][c].w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint h = h0 + q;
        float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        if constexpr (IS_SPLIT) {
            float w[4], l_all = 0.0f;
            for (uint s = 0u; s < 4u; ++s) {
                w[s] = (tg_m[s] == -INFINITY || m_all == -INFINITY) ? 0.0f : fast::exp(tg_m[s] - m_all);
                l_all += tg_l[s] * w[s];
            }
            ulong po = ((ulong(tok) * p.num_heads + h) * n_splits + split) * split_stride;
            if (tid == 0u) { dst_buf[po] = m_all; dst_buf[po + 1u] = l_all; }
            for (uint d = tid; d < hd; d += 128u) {
                dst_buf[po + 4u + d] = tg_acc[0][d] * w[0] + tg_acc[1][d] * w[1]
                                     + tg_acc[2][d] * w[2] + tg_acc[3][d] * w[3];
            }
        } else {
            float sink_val = p.has_sink ? sinks[ulong(tok) * p.num_heads + h] : -INFINITY;
            if (p.has_sink) m_all = max(m_all, sink_val);
            float w[4], l_all = (p.has_sink && m_all > -INFINITY) ? fast::exp(sink_val - m_all) : 0.0f;
            for (uint s = 0u; s < 4u; ++s) {
                w[s] = (tg_m[s] == -INFINITY || m_all == -INFINITY) ? 0.0f : fast::exp(tg_m[s] - m_all);
                l_all += tg_l[s] * w[s];
            }
            float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            ulong q_off = (ulong(tok) * p.num_heads + h) * hd;
            for (uint d = tid; d < hd; d += 128u) {
                float val = (tg_acc[0][d] * w[0] + tg_acc[1][d] * w[1]
                           + tg_acc[2][d] * w[2] + tg_acc[3][d] * w[3]) * inv_l;
                val = prim_maybe_bf16(val, p.flags);
                if (p.has_gate) val = prim_maybe_bf16(val * prim_sigmoid(gate[q_off + d]), p.flags);
                dst_buf[q_off + d] = val;
            }
        }
    }
}

kernel void prim_gqa_vec(constant PrimGqaParams &p [[buffer(0)]],
                         device const float *q_in [[buffer(1)]],
                         device const uchar *kv_buf [[buffer(2)]],
                         device const float *rel_states [[buffer(3)]],
                         device const float *rel_proj_t [[buffer(4)]],
                         device const float *sinks [[buffer(5)]],
                         device const float *gate [[buffer(6)]],
                         device float *out [[buffer(7)]],
                         device const uint *stop [[buffer(8)]],
                         uint2 tgid [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tg_m[4], tg_l[4], tg_acc[4][260];
    prim_gqa_vec_core<false>(p, 1u, 0u, q_in, kv_buf, rel_states, rel_proj_t, sinks, gate, out,
                             stop, tg_m, tg_l, tg_acc, uint3(tgid.x, tgid.y, 0u), tid, lane, sg);
}

kernel void prim_gqa_split(constant PrimGqaSplitParams &sp [[buffer(0)]],
                           device const float *q_in [[buffer(1)]],
                           device const uchar *kv_buf [[buffer(2)]],
                           device const float *rel_states [[buffer(3)]],
                           device const float *rel_proj_t [[buffer(4)]],
                           device float *partials [[buffer(5)]],
                           device const uint *stop [[buffer(6)]],
                           uint3 tgid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tg_m[4], tg_l[4], tg_acc[4][260];
    prim_gqa_vec_core<true>(sp.base, sp.n_splits, sp.split_stride, q_in, kv_buf, rel_states, rel_proj_t,
                            q_in, q_in, partials, stop, tg_m, tg_l, tg_acc, tgid, tid, lane, sg);
}

kernel void prim_gqa_reduce(constant PrimGqaSplitParams &sp [[buffer(0)]],
                            device const float *partials [[buffer(1)]],
                            device const float *sinks [[buffer(2)]],
                            device const float *gate [[buffer(3)]],
                            device float *out [[buffer(4)]],
                            device const uint *stop [[buffer(5)]],
                            uint2 tgid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    constant PrimGqaParams &p = sp.base;
    uint h = tgid.x, tok = tgid.y;
    if (*stop || h >= p.num_heads || tok >= p.tokens) return;
    threadgroup float tg_w[32];
    ulong base = (ulong(tok) * p.num_heads + h) * sp.n_splits * sp.split_stride;
    if (sg == 0u) {
        float ms = (lane < sp.n_splits) ? partials[base + ulong(lane) * sp.split_stride] : -INFINITY;
        float ls = (lane < sp.n_splits) ? partials[base + ulong(lane) * sp.split_stride + 1u] : 0.0f;
        float sink_val = p.has_sink ? sinks[ulong(tok) * p.num_heads + h] : -INFINITY;
        float m_all = max(simd_max(ms), sink_val);
        float ws = (ms == -INFINITY || m_all == -INFINITY) ? 0.0f : fast::exp(ms - m_all);
        float l_all = simd_sum(ls * ws) + ((p.has_sink && m_all > -INFINITY) ? fast::exp(sink_val - m_all) : 0.0f);
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        tg_w[lane] = ws * inv_l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong q_off = (ulong(tok) * p.num_heads + h) * p.head_dim;
    for (uint d = tid; d < p.head_dim; d += 128u) {
        float val = 0.0f;
        for (uint s = 0u; s < sp.n_splits; ++s) {
            float ws = tg_w[s];
            if (ws != 0.0f) val = fma(ws, partials[base + ulong(s) * sp.split_stride + 4u + d], val);
        }
        val = prim_maybe_bf16(val, p.flags);
        if (p.has_gate) val = prim_maybe_bf16(val * prim_sigmoid(gate[q_off + d]), p.flags);
        out[q_off + d] = val;
    }
}

kernel void prim_gqa_attn(constant PrimGqaParams &p [[buffer(0)]],
                          device const float *q_in [[buffer(1)]],
                          device const uchar *kv_buf [[buffer(2)]],
                          device const float *rel_states [[buffer(3)]],
                          device const float *rel_proj_t [[buffer(4)]],
                          device const float *sinks [[buffer(5)]],
                          device const float *gate [[buffer(6)]],
                          device float *out [[buffer(7)]],
                          device const uint *stop [[buffer(8)]],
                          uint2 tgid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    uint h = tgid.x, tok = tgid.y;
    if (*stop || h >= p.num_heads || tok >= p.tokens) return;
    uint hd = p.head_dim, kv_dim = p.num_kv_heads * hd;
    uint kh = h / (p.num_heads / p.num_kv_heads), pos = p.base_pos + tok;
    uint win_start = (p.sliding_window && pos + 1u > p.sliding_window) ? (pos + 1u - p.sliding_window) : 0u;
    uint n_kv = (pos + 1u) - win_start, n_chunks = (hd + 31u) >> 5;
    ulong plane = ulong(p.kv_cap) * kv_dim, q_off = (ulong(tok) * p.num_heads + h) * hd;

    float q_reg[8];
    for (uint c = 0u; c < n_chunks; ++c) {
        uint d = lane + c * 32u;
        q_reg[c] = (d < hd) ? q_in[q_off + d] : 0.0f;
    }
    float r_reg = (p.d_rel && lane < p.d_rel)
        ? rel_states[(ulong(tok) * p.num_heads + h) * p.d_rel + lane] : 0.0f;

    float m_sg = -INFINITY, l_sg = 0.0f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    device const half *kh_b = reinterpret_cast<device const half *>(kv_buf);
    device const half *vh_b = kh_b + plane;
    device const float *kf_b = reinterpret_cast<device const float *>(kv_buf);
    device const float *vf_b = kf_b + plane;

    for (uint idx = sg; idx < n_kv; idx += 4u) {
        uint t = win_start + idx;
        ulong kv_off = ulong(p.sliding_window ? (t % p.kv_cap) : t) * kv_dim + ulong(kh) * hd;
        float qk = 0.0f, v_cur[8];
        for (uint c = 0u; c < n_chunks; ++c) {
            uint d = lane + c * 32u;
            if (d < hd) {
                float kv = p.kv_fp16 ? float(kh_b[kv_off + d]) : kf_b[kv_off + d];
                v_cur[c] = p.kv_fp16 ? float(vh_b[kv_off + d]) : vf_b[kv_off + d];
                qk = fma(q_reg[c], kv, qk);
            } else {
                v_cur[c] = 0.0f;
            }
        }
        float score = simd_sum(qk) * p.attn_scale;
        if (p.d_rel && (pos - t) < p.rel_extent) {
            uint dist = pos - t;
            float rb = 0.0f;
            if (p.d_rel <= 32u) {
                if (lane < p.d_rel) rb = r_reg * rel_proj_t[ulong(dist) * p.d_rel + lane];
            } else {
                ulong ro = (ulong(tok) * p.num_heads + h) * p.d_rel;
                for (uint ri = lane; ri < p.d_rel; ri += 32u)
                    rb = fma(rel_states[ro + ri], rel_proj_t[ulong(dist) * p.d_rel + ri], rb);
            }
            score += simd_sum(rb);
        }
        float new_m = max(m_sg, score);
        float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - new_m);
        float beta = exp(score - new_m);
        l_sg = l_sg * alpha + beta;
        m_sg = new_m;
        for (uint c = 0u; c < n_chunks; ++c) acc[c] = fma(acc[c], alpha, beta * v_cur[c]);
    }

    threadgroup float tg_m[4], tg_l[4], tg_acc[4][256];
    if (lane == 0u) { tg_m[sg] = m_sg; tg_l[sg] = l_sg; }
    for (uint c = 0u; c < n_chunks; ++c) {
        uint d = lane + c * 32u;
        if (d < hd) tg_acc[sg][d] = acc[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sink_val = p.has_sink ? sinks[ulong(tok) * p.num_heads + h] : -INFINITY;
    float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
    if (p.has_sink) m_all = max(m_all, sink_val);
    float w[4], l_all = p.has_sink ? exp(sink_val - m_all) : 0.0f;
    for (uint s = 0u; s < 4u; ++s) {
        w[s] = (tg_m[s] == -INFINITY) ? 0.0f : exp(tg_m[s] - m_all);
        l_all += tg_l[s] * w[s];
    }
    float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    for (uint d = tid; d < hd; d += 128u) {
        float val = (tg_acc[0][d] * w[0] + tg_acc[1][d] * w[1]
                   + tg_acc[2][d] * w[2] + tg_acc[3][d] * w[3]) * inv_l;
        val = prim_maybe_bf16(val, p.flags);
        if (p.has_gate) val = prim_maybe_bf16(val * prim_sigmoid(gate[q_off + d]), p.flags);
        out[q_off + d] = val;
    }
}

// 8. Biased Sigmoid Top-K Router + Resident Slab Check & Miss Capture
struct PrimExpertSlot {
    ulong w13_addr, w2_addr;
    float w13_tscale, w2_tscale;
    uint w13_sc_off, w2_sc_off;
};

struct PrimRouterParams {
    uint tokens, num_experts, top_k, layer_id, max_misses;
    float route_scale;
};

kernel void prim_router_topk_check(constant PrimRouterParams &p [[buffer(0)]],
                                   device const float *logits [[buffer(1)]],
                                   device const float *bias [[buffer(2)]],
                                   device const PrimExpertSlot *table [[buffer(3)]],
                                   device PrimExpertSlot *selected [[buffer(4)]],
                                   device float *weights [[buffer(5)]],
                                   device uint *selected_ids [[buffer(6)]],
                                   device atomic_uint *miss_buf [[buffer(7)]],
                                   device atomic_uint *stop_flag [[buffer(8)]],
                                   uint tok [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
    if (atomic_load_explicit(stop_flag, memory_order_relaxed) != 0u || tok >= p.tokens) return;
    threadgroup float tg_score[512], tg_biased[512], sg_best_val[8], tg_picked_score[16];
    threadgroup uint sg_best_id[8], tg_picked[16];

    uint n = p.num_experts;
    device const float *row = logits + ulong(tok) * n;
    for (uint e = tid; e < n; e += 256u) {
        float sc = prim_sigmoid(row[e]);
        tg_score[e] = sc;
        tg_biased[e] = sc + bias[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < p.top_k; ++k) {
        float my_val = -INFINITY;
        uint my_id = n;
        for (uint e = tid; e < n; e += 256u) {
            float v = tg_biased[e];
            if (v > my_val) { my_val = v; my_id = e; }
        }
        float smax = simd_max(my_val);
        uint sid = simd_min(my_val == smax ? my_id : n);
        if (lane == 0u) { sg_best_val[sg] = smax; sg_best_id[sg] = sid; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float v = (lane < 8u) ? sg_best_val[lane] : -INFINITY;
            uint id = (lane < 8u) ? sg_best_id[lane] : n;
            float gmax = simd_max(v);
            uint gid = simd_min(v == gmax ? id : n);
            if (lane == 0u) {
                tg_picked[k] = gid;
                tg_picked_score[k] = tg_score[gid];
                tg_biased[gid] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float mass = 1e-20f;
        for (uint k = 0u; k < p.top_k; ++k) mass += tg_picked_score[k];
        float inv = p.route_scale / mass;
        bool any_miss = false;
        for (uint k = 0u; k < p.top_k; ++k) {
            uint e = tg_picked[k], slot_idx = tok * p.top_k + k;
            PrimExpertSlot es = table[e];
            selected[slot_idx] = es;
            weights[slot_idx] = tg_picked_score[k] * inv;
            selected_ids[slot_idx] = e;
            if (es.w13_addr == 0ul || es.w2_addr == 0ul) {
                any_miss = true;
                uint pos = atomic_fetch_add_explicit(&miss_buf[0], 1u, memory_order_relaxed);
                if (pos < p.max_misses)
                    atomic_store_explicit(&miss_buf[1u + pos], (p.layer_id << 16) | (e & 0xffffu), memory_order_relaxed);
            }
        }
        if (any_miss) atomic_store_explicit(stop_flag, 1u, memory_order_relaxed);
    }
}

// 9 & 10. Generic Indirect Resident MoE W13 (+ Interleaved GLU + Optional LoRA) & W2 Combine
struct PrimMoeParams {
    uint tokens, top_k, hidden, inter, act_mode, flags;
    uint lora_w1_rank, lora_w3_rank, lora_flags, pad0;
    float beta_gate, beta_up, lora_w1_scale, lora_w3_scale;
};

template <int FMT>
inline void prim_quant_unpack8(device const uchar *wrow, device const uchar *srow,
                               uint g, thread float4 &wa, thread float4 &wb) {
    if constexpr (FMT == 10 || FMT == 8) {
        uint pk = reinterpret_cast<device const uint *>(wrow)[g];
        float sc = (FMT == 10) ? float(kQuantFp8E4M3[srow[g >> 1]]) : quant_ue8m0_to_float(srow[g >> 2]);
        wa = float4(quant_decode_fp4_u16(ushort(pk))) * sc;
        wb = float4(quant_decode_fp4_u16(ushort(pk >> 16))) * sc;
    } else if constexpr (FMT == 7) {
        uint2 pk = reinterpret_cast<device const uint2 *>(wrow)[g];
        float sc = quant_ue8m0_to_float(srow[g >> 2]);
        wa = float4(quant_decode_fp8_u32(pk.x)) * sc;
        wb = float4(quant_decode_fp8_u32(pk.y)) * sc;
    } else {
        uint4 pk = reinterpret_cast<device const uint4 *>(wrow)[g];
        wa = float4(as_type<bfloat4>(pk.xy));
        wb = float4(as_type<bfloat4>(pk.zw));
    }
}

inline void prim_fp4_unpack16(uint2 pk, float sc,
                              thread float4 &w0, thread float4 &w1,
                              thread float4 &w2, thread float4 &w3) {
    w0 = float4(quant_decode_fp4_u16(ushort(pk.x))) * sc;
    w1 = float4(quant_decode_fp4_u16(ushort(pk.x >> 16))) * sc;
    w2 = float4(quant_decode_fp4_u16(ushort(pk.y))) * sc;
    w3 = float4(quant_decode_fp4_u16(ushort(pk.y >> 16))) * sc;
}

inline float prim_fp4_dot16(uint2 pk, float sc, float4 xa, float4 xb, float4 xc, float4 xd) {
    float d = dot(float4(quant_decode_fp4_u16(ushort(pk.x))),       xa)
            + dot(float4(quant_decode_fp4_u16(ushort(pk.x >> 16))), xb)
            + dot(float4(quant_decode_fp4_u16(ushort(pk.y))),       xc)
            + dot(float4(quant_decode_fp4_u16(ushort(pk.y >> 16))), xd);
    return d * sc;
}

template <int FMT>
inline void prim_moe_w13_fp4_step(uint col, uint lane, device const float4 *x4,
                                  device const uint2 *wg0_2, device const uint2 *wu0_2,
                                  device const uint2 *wg1_2, device const uint2 *wu1_2,
                                  device const uchar *sg0, device const uchar *su0,
                                  device const uchar *sg1, device const uchar *su1,
                                  thread float &ag0, thread float &au0,
                                  thread float &ag1, thread float &au1) {
    uint wi = (col >> 4) + lane;
    uint gi = (FMT == 10) ? wi : ((col >> 5) + (lane >> 1));
    ulong xo = ulong(col >> 2) + ulong(lane) * 4ul;
    float4 xa = x4[xo], xb = x4[xo + 1ul], xc = x4[xo + 2ul], xd = x4[xo + 3ul];
    float sc_g0 = (FMT == 10) ? float(kQuantFp8E4M3[sg0[gi]]) : quant_ue8m0_to_float(sg0[gi]);
    float sc_u0 = (FMT == 10) ? float(kQuantFp8E4M3[su0[gi]]) : quant_ue8m0_to_float(su0[gi]);
    float sc_g1 = (FMT == 10) ? float(kQuantFp8E4M3[sg1[gi]]) : quant_ue8m0_to_float(sg1[gi]);
    float sc_u1 = (FMT == 10) ? float(kQuantFp8E4M3[su1[gi]]) : quant_ue8m0_to_float(su1[gi]);
    ag0 += prim_fp4_dot16(wg0_2[wi], sc_g0, xa, xb, xc, xd);
    au0 += prim_fp4_dot16(wu0_2[wi], sc_u0, xa, xb, xc, xd);
    ag1 += prim_fp4_dot16(wg1_2[wi], sc_g1, xa, xb, xc, xd);
    au1 += prim_fp4_dot16(wu1_2[wi], sc_u1, xa, xb, xc, xd);
}

template <int FMT>
inline void prim_moe_w13_grp_fp4_step(uint col, uint lane, uint cnt,
                                      thread device const float4 *const *xs,
                                      device const uint2 *wg0_2, device const uint2 *wu0_2,
                                      device const uint2 *wg1_2, device const uint2 *wu1_2,
                                      device const uchar *sg0, device const uchar *su0,
                                      device const uchar *sg1, device const uchar *su1,
                                      thread float *ag0, thread float *au0,
                                      thread float *ag1, thread float *au1) {
    uint wi = (col >> 4) + lane;
    uint si = (FMT == 10) ? wi : ((col >> 5) + (lane >> 1));
    ulong xo = ulong(col >> 2) + ulong(lane) * 4ul;
    float sc_g0 = (FMT == 10) ? float(kQuantFp8E4M3[sg0[si]]) : quant_ue8m0_to_float(sg0[si]);
    float sc_u0 = (FMT == 10) ? float(kQuantFp8E4M3[su0[si]]) : quant_ue8m0_to_float(su0[si]);
    float sc_g1 = (FMT == 10) ? float(kQuantFp8E4M3[sg1[si]]) : quant_ue8m0_to_float(sg1[si]);
    float sc_u1 = (FMT == 10) ? float(kQuantFp8E4M3[su1[si]]) : quant_ue8m0_to_float(su1[si]);
    float4 w0a, w0b, w0c, w0d, u0a, u0b, u0c, u0d;
    float4 w1a, w1b, w1c, w1d, u1a, u1b, u1c, u1d;
    prim_fp4_unpack16(wg0_2[wi], sc_g0, w0a, w0b, w0c, w0d);
    prim_fp4_unpack16(wu0_2[wi], sc_u0, u0a, u0b, u0c, u0d);
    prim_fp4_unpack16(wg1_2[wi], sc_g1, w1a, w1b, w1c, w1d);
    prim_fp4_unpack16(wu1_2[wi], sc_u1, u1a, u1b, u1c, u1d);
    for (uint c = 0u; c < cnt; ++c) {
        float4 xa = xs[c][xo], xb = xs[c][xo + 1ul], xc = xs[c][xo + 2ul], xd = xs[c][xo + 3ul];
        ag0[c] += dot(w0a, xa) + dot(w0b, xb) + dot(w0c, xc) + dot(w0d, xd);
        au0[c] += dot(u0a, xa) + dot(u0b, xb) + dot(u0c, xc) + dot(u0d, xd);
        ag1[c] += dot(w1a, xa) + dot(w1b, xb) + dot(w1c, xc) + dot(w1d, xd);
        au1[c] += dot(u1a, xa) + dot(u1b, xb) + dot(u1c, xc) + dot(u1d, xd);
    }
}

template <int FMT>
inline void prim_moe_w2_grp_fp4_step(uint col, uint lane, uint cnt,
                                     thread device const float4 *const *xs,
                                     device const uint2 *w0_2, device const uint2 *w1_2,
                                     device const uchar *s0, device const uchar *s1,
                                     thread float *a0, thread float *a1) {
    uint wi = (col >> 4) + lane;
    uint si = (FMT == 10) ? wi : ((col >> 5) + (lane >> 1));
    ulong xo = ulong(col >> 2) + ulong(lane) * 4ul;
    float sc0 = (FMT == 10) ? float(kQuantFp8E4M3[s0[si]]) : quant_ue8m0_to_float(s0[si]);
    float sc1 = (FMT == 10) ? float(kQuantFp8E4M3[s1[si]]) : quant_ue8m0_to_float(s1[si]);
    float4 f0a, f0b, f0c, f0d, f1a, f1b, f1c, f1d;
    prim_fp4_unpack16(w0_2[wi], sc0, f0a, f0b, f0c, f0d);
    prim_fp4_unpack16(w1_2[wi], sc1, f1a, f1b, f1c, f1d);
    for (uint c = 0u; c < cnt; ++c) {
        float4 xa = xs[c][xo], xb = xs[c][xo + 1ul], xc = xs[c][xo + 2ul], xd = xs[c][xo + 3ul];
        a0[c] += dot(f0a, xa) + dot(f0b, xb) + dot(f0c, xc) + dot(f0d, xd);
        a1[c] += dot(f1a, xa) + dot(f1b, xb) + dot(f1c, xc) + dot(f1d, xd);
    }
}

template <int FMT>
inline float prim_quant_dot8(device const uchar *wrow, device const uchar *srow,
                             uint g, float4 xa, float4 xb, half4 hxa, half4 hxb) {
    if constexpr (FMT == 10 || FMT == 8) { // NVFP4 (g16 FP8) or MXFP4 (g32 UE8M0)
        uint pk = reinterpret_cast<device const uint *>(wrow)[g];
        float sc = (FMT == 10) ? float(kQuantFp8E4M3[srow[g >> 1]]) : quant_ue8m0_to_float(srow[g >> 2]);
        float d = float(dot(quant_decode_fp4_u16(ushort(pk)), hxa)
                      + dot(quant_decode_fp4_u16(ushort(pk >> 16)), hxb));
        return d * sc;
    } else if constexpr (FMT == 7) { // MXFP8 (g32 UE8M0)
        uint2 pk = reinterpret_cast<device const uint2 *>(wrow)[g];
        float sc = quant_ue8m0_to_float(srow[g >> 2]);
        return (dot(float4(quant_decode_fp8_u32(pk.x)), xa)
              + dot(float4(quant_decode_fp8_u32(pk.y)), xb)) * sc;
    } else { // BF16 dense
        uint4 pk = reinterpret_cast<device const uint4 *>(wrow)[g];
        return dot(float4(as_type<bfloat4>(pk.xy)), xa) + dot(float4(as_type<bfloat4>(pk.zw)), xb);
    }
}

inline void prim_moe_lora_b_accum(uint slot, uint top_k, uint inter, uint j0, bool has1,
                                  uint rank, uint flags, uint shift, float scale,
                                  device const uint *selected_ids, device const float *h_buf,
                                  device const bfloat *w_b, uint lane,
                                  thread float &a0, thread float &a1) {
    uint h_row = (flags & (1u << shift)) ? (slot / top_k) : slot;
    uint eb = (flags & (2u << shift)) ? 0u : selected_ids[slot];
    device const float *hr = h_buf + ulong(h_row) * rank;
    device const bfloat *b0 = w_b + (ulong(eb) * inter + j0) * rank;
    device const bfloat *b1 = has1 ? (b0 + rank) : b0;
    float d0 = 0.0f, d1 = 0.0f;
    for (uint r = lane; r < rank; r += 32u) {
        float hv = hr[r];
        d0 = fma(hv, float(b0[r]), d0);
        d1 = fma(hv, float(b1[r]), d1);
    }
    a0 = fma(simd_sum(d0), scale, a0);
    a1 = fma(simd_sum(d1), scale, a1);
}

template <int FMT>
inline void prim_moe_w13_impl(constant PrimMoeParams &p,
                              device const PrimExpertSlot *selected,
                              device const float *x_in,
                              device float *act_out,
                              device const uint *selected_ids,
                              device const float *h1,
                              device const bfloat *w1_b,
                              device const float *h3,
                              device const bfloat *w3_b,
                              device const uint *stop,
                              uint2 tgid, uint sg, uint nsgs, uint lane) {
    if (*stop) return;
    uint j0 = (tgid.x * nsgs + sg) * 2u, j1 = j0 + 1u, slot = tgid.y;
    if (j0 >= p.inter || slot >= p.tokens * p.top_k) return;
    bool has1 = j1 < p.inter;
    PrimExpertSlot es = selected[slot];
    if (es.w13_addr == 0ul) return;

    uint K = p.hidden;
    device const uchar *w_base = reinterpret_cast<device const uchar *>(es.w13_addr);
    device const uchar *s_base = w_base + es.w13_sc_off;
    ulong ws = quant_row_stride_bytes<FMT>(K), ss = quant_scale_row_stride_bytes<FMT>(K);
    device const uchar *wg0 = w_base + ulong(2u * j0) * ws, *wu0 = wg0 + ws;
    device const uchar *wg1 = has1 ? (wu0 + ws) : wg0, *wu1 = has1 ? (wg1 + ws) : wu0;
    device const uchar *sg0 = s_base + ulong(2u * j0) * ss, *su0 = sg0 + ss;
    device const uchar *sg1 = has1 ? (su0 + ss) : sg0, *su1 = has1 ? (sg1 + ss) : su0;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x_in + ulong(slot / p.top_k) * K);

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    if constexpr (FMT == 8 || FMT == 10) {
        if ((K & 255u) == 0u) {
            auto wg0_2 = reinterpret_cast<device const uint2 *>(wg0);
            auto wu0_2 = reinterpret_cast<device const uint2 *>(wu0);
            auto wg1_2 = reinterpret_cast<device const uint2 *>(wg1);
            auto wu1_2 = reinterpret_cast<device const uint2 *>(wu1);
            uint col = 0u;
            for (; col + 512u <= K; col += 512u) {
                prim_moe_w13_fp4_step<FMT>(col, lane, x4, wg0_2, wu0_2, wg1_2, wu1_2, sg0, su0, sg1, su1, ag0, au0, ag1, au1);
            }
            if (col + 256u <= K && lane < 16u) {
                prim_moe_w13_fp4_step<FMT>(col, lane, x4, wg0_2, wu0_2, wg1_2, wu1_2, sg0, su0, sg1, su1, ag0, au0, ag1, au1);
            }
        } else {
            for (uint g = lane; g < (K >> 3); g += 32u) {
                float4 xa = x4[ulong(g) << 1], xb = x4[(ulong(g) << 1) + 1ul];
                half4 hxa = half4(xa), hxb = half4(xb);
                ag0 += prim_quant_dot8<FMT>(wg0, sg0, g, xa, xb, hxa, hxb);
                au0 += prim_quant_dot8<FMT>(wu0, su0, g, xa, xb, hxa, hxb);
                ag1 += prim_quant_dot8<FMT>(wg1, sg1, g, xa, xb, hxa, hxb);
                au1 += prim_quant_dot8<FMT>(wu1, su1, g, xa, xb, hxa, hxb);
            }
        }
    } else {
        for (uint g = lane; g < (K >> 3); g += 32u) {
            float4 xa = x4[ulong(g) << 1], xb = x4[(ulong(g) << 1) + 1ul];
            half4 hxa = half4(xa), hxb = half4(xb);
            ag0 += prim_quant_dot8<FMT>(wg0, sg0, g, xa, xb, hxa, hxb);
            au0 += prim_quant_dot8<FMT>(wu0, su0, g, xa, xb, hxa, hxb);
            ag1 += prim_quant_dot8<FMT>(wg1, sg1, g, xa, xb, hxa, hxb);
            au1 += prim_quant_dot8<FMT>(wu1, su1, g, xa, xb, hxa, hxb);
        }
    }
    ag0 = simd_sum(ag0); au0 = simd_sum(au0);
    ag1 = simd_sum(ag1); au1 = simd_sum(au1);
    if constexpr (FMT == 10) {
        ag0 *= es.w13_tscale; au0 *= es.w13_tscale;
        ag1 *= es.w13_tscale; au1 *= es.w13_tscale;
    }
    if (p.lora_w1_rank != 0u) {
        prim_moe_lora_b_accum(slot, p.top_k, p.inter, j0, has1, p.lora_w1_rank, p.lora_flags, 0u,
                              p.lora_w1_scale, selected_ids, h1, w1_b, lane, ag0, ag1);
    }
    if (p.lora_w3_rank != 0u) {
        prim_moe_lora_b_accum(slot, p.top_k, p.inter, j0, has1, p.lora_w3_rank, p.lora_flags, 2u,
                              p.lora_w3_scale, selected_ids, h3, w3_b, lane, au0, au1);
    }
    if (lane == 0u) {
        float y0 = (p.act_mode == 0u)
            ? (prim_situ(ag0, p.beta_gate) * prim_softcap(au0, p.beta_up))
            : ((ag0 * prim_sigmoid(ag0)) * au0);
        act_out[ulong(slot) * p.inter + j0] = prim_maybe_bf16(y0, p.flags);
        if (has1) {
            float y1 = (p.act_mode == 0u)
                ? (prim_situ(ag1, p.beta_gate) * prim_softcap(au1, p.beta_up))
                : ((ag1 * prim_sigmoid(ag1)) * au1);
            act_out[ulong(slot) * p.inter + j1] = prim_maybe_bf16(y1, p.flags);
        }
    }
}

template <int FMT>
inline void prim_moe_w2_impl(constant PrimMoeParams &p,
                             device const PrimExpertSlot *selected,
                             device const float *weights,
                             device const float *act_in,
                             device float *out,
                             device const uint *stop,
                             threadgroup float *partials,
                             uint2 group, uint lane, uint sg) {
    if (*stop) return;
    uint row = group.x, tok = group.y;
    if (row >= p.hidden || tok >= p.tokens || sg >= p.top_k) return;
    uint slot = tok * p.top_k + sg;
    PrimExpertSlot es = selected[slot];
    if (es.w2_addr == 0ul) return;

    uint K = p.inter;
    device const uchar *w_base = reinterpret_cast<device const uchar *>(es.w2_addr);
    device const uchar *wrow = w_base + ulong(row) * quant_row_stride_bytes<FMT>(K);
    device const uchar *srow = w_base + es.w2_sc_off + ulong(row) * quant_scale_row_stride_bytes<FMT>(K);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(act_in + ulong(slot) * K);

    float acc = 0.0f;
    if constexpr (FMT == 8 || FMT == 10) {
        if ((K & 255u) == 0u) {
            device const uint2 *w64 = reinterpret_cast<device const uint2 *>(wrow);
            uint col = 0u;
            for (; col + 512u <= K; col += 512u) {
                uint wi = (col >> 4) + lane;
                uint gi = (FMT == 10) ? wi : ((col >> 5) + (lane >> 1));
                float sc = (FMT == 10) ? float(kQuantFp8E4M3[srow[gi]]) : quant_ue8m0_to_float(srow[gi]);
                ulong xo = ulong(col >> 2) + ulong(lane) * 4ul;
                acc += prim_fp4_dot16(w64[wi], sc, x4[xo], x4[xo + 1ul], x4[xo + 2ul], x4[xo + 3ul]);
            }
            if (col + 256u <= K && lane < 16u) {
                uint wi = (col >> 4) + lane;
                uint gi = (FMT == 10) ? wi : ((col >> 5) + (lane >> 1));
                float sc = (FMT == 10) ? float(kQuantFp8E4M3[srow[gi]]) : quant_ue8m0_to_float(srow[gi]);
                ulong xo = ulong(col >> 2) + ulong(lane) * 4ul;
                acc += prim_fp4_dot16(w64[wi], sc, x4[xo], x4[xo + 1ul], x4[xo + 2ul], x4[xo + 3ul]);
            }
        } else {
            for (uint g = lane; g < (K >> 3); g += 32u) {
                float4 xa = x4[ulong(g) << 1], xb = x4[(ulong(g) << 1) + 1ul];
                acc += prim_quant_dot8<FMT>(wrow, srow, g, xa, xb, half4(xa), half4(xb));
            }
        }
    } else {
        for (uint g = lane; g < (K >> 3); g += 32u) {
            float4 xa = x4[ulong(g) << 1], xb = x4[(ulong(g) << 1) + 1ul];
            acc += prim_quant_dot8<FMT>(wrow, srow, g, xa, xb, half4(xa), half4(xb));
        }
    }

    acc = simd_sum(acc);
    if constexpr (FMT == 10) acc *= es.w2_tscale;
    if (lane == 0u) partials[sg] = acc * weights[slot];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float total = simd_sum((lane < p.top_k) ? partials[lane] : 0.0f);
        if (lane == 0u) out[ulong(tok) * p.hidden + row] = prim_maybe_bf16(total, p.flags);
    }
}

// 10b. GPU MoE Slot Bucketing & Expert-Deduplicated Grouped W13 / W2 (M >= 4 prefill)
struct PrimMoeGroup {
    uint count;
    uint slots[4];
    uint pad[3];
};

struct PrimMoeBucketParams {
    uint total_slots;
};

kernel void prim_moe_bucket_slots(constant PrimMoeBucketParams &p [[buffer(0)]],
                                  device const uint *selected_ids [[buffer(1)]],
                                  device uint *group_count [[buffer(2)]],
                                  device PrimMoeGroup *groups [[buffer(3)]],
                                  device const uint *stop [[buffer(4)]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup ushort tg_grp[512];
    threadgroup uchar tg_len[512];
    for (uint i = tid; i < 512u; i += 128u) {
        tg_grp[i] = 0xFFFFu;
        tg_len[i] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint n_groups = 0u;
        for (uint s = 0u; s < p.total_slots; ++s) {
            uint eid = selected_ids[s];
            if (eid < 512u) {
                ushort gi = tg_grp[eid];
                if (gi == 0xFFFFu || tg_len[eid] == 4u) {
                    gi = ushort(n_groups++);
                    tg_grp[eid] = gi;
                    tg_len[eid] = 0u;
                    groups[gi].count = 0u;
                }
                uint c = tg_len[eid];
                groups[gi].slots[c] = s;
                groups[gi].count = c + 1u;
                tg_len[eid] = uchar(c + 1u);
            } else {
                uint gi = n_groups++;
                groups[gi].count = 1u;
                groups[gi].slots[0] = s;
            }
        }
        *group_count = n_groups;
    }
}

template <int FMT>
inline void prim_moe_w13_grouped_impl(constant PrimMoeParams &p,
                                      device const PrimExpertSlot *selected,
                                      device const float *x_in,
                                      device float *act_out,
                                      device const uint *selected_ids,
                                      device const float *h1,
                                      device const bfloat *w1_b,
                                      device const float *h3,
                                      device const bfloat *w3_b,
                                      device const uint *group_count,
                                      device const PrimMoeGroup *groups,
                                      device const uint *stop,
                                      uint2 tgid, uint sg, uint nsgs, uint lane) {
    if (*stop) return;
    uint j0 = (tgid.x * nsgs + sg) * 2u, j1 = j0 + 1u, gi = tgid.y;
    if (j0 >= p.inter || gi >= *group_count) return;
    bool has1 = j1 < p.inter;
    PrimMoeGroup grp = groups[gi];
    uint cnt = grp.count;
    if (cnt == 0u) return;
    PrimExpertSlot es = selected[grp.slots[0]];
    if (es.w13_addr == 0ul) return;

    uint K = p.hidden;
    device const uchar *w_base = reinterpret_cast<device const uchar *>(es.w13_addr);
    device const uchar *s_base = w_base + es.w13_sc_off;
    ulong ws = quant_row_stride_bytes<FMT>(K), ss = quant_scale_row_stride_bytes<FMT>(K);
    device const uchar *wg0 = w_base + ulong(2u * j0) * ws, *wu0 = wg0 + ws;
    device const uchar *wg1 = has1 ? (wu0 + ws) : wg0, *wu1 = has1 ? (wg1 + ws) : wu0;
    device const uchar *sg0 = s_base + ulong(2u * j0) * ss, *su0 = sg0 + ss;
    device const uchar *sg1 = has1 ? (su0 + ss) : sg0, *su1 = has1 ? (sg1 + ss) : su0;

    device const float4 *xs[4];
    for (uint c = 0u; c < cnt; ++c) {
        xs[c] = reinterpret_cast<device const float4 *>(x_in + ulong(grp.slots[c] / p.top_k) * K);
    }

    float ag0[4] = {0, 0, 0, 0}, au0[4] = {0, 0, 0, 0};
    float ag1[4] = {0, 0, 0, 0}, au1[4] = {0, 0, 0, 0};
    if constexpr (FMT == 8 || FMT == 10) {
        if ((K & 255u) == 0u) {
            auto wg0_2 = reinterpret_cast<device const uint2 *>(wg0);
            auto wu0_2 = reinterpret_cast<device const uint2 *>(wu0);
            auto wg1_2 = reinterpret_cast<device const uint2 *>(wg1);
            auto wu1_2 = reinterpret_cast<device const uint2 *>(wu1);
            uint col = 0u;
            for (; col + 512u <= K; col += 512u) {
                prim_moe_w13_grp_fp4_step<FMT>(col, lane, cnt, xs, wg0_2, wu0_2, wg1_2, wu1_2, sg0, su0, sg1, su1, ag0, au0, ag1, au1);
            }
            if (col + 256u <= K && lane < 16u) {
                prim_moe_w13_grp_fp4_step<FMT>(col, lane, cnt, xs, wg0_2, wu0_2, wg1_2, wu1_2, sg0, su0, sg1, su1, ag0, au0, ag1, au1);
            }
        } else {
            for (uint g = lane; g < (K >> 3); g += 32u) {
                float4 g0a, g0b, u0a, u0b, g1a, g1b, u1a, u1b;
                prim_quant_unpack8<FMT>(wg0, sg0, g, g0a, g0b);
                prim_quant_unpack8<FMT>(wu0, su0, g, u0a, u0b);
                prim_quant_unpack8<FMT>(wg1, sg1, g, g1a, g1b);
                prim_quant_unpack8<FMT>(wu1, su1, g, u1a, u1b);
                for (uint c = 0u; c < cnt; ++c) {
                    float4 xa = xs[c][ulong(g) << 1], xb = xs[c][(ulong(g) << 1) + 1ul];
                    ag0[c] += dot(g0a, xa) + dot(g0b, xb);
                    au0[c] += dot(u0a, xa) + dot(u0b, xb);
                    ag1[c] += dot(g1a, xa) + dot(g1b, xb);
                    au1[c] += dot(u1a, xa) + dot(u1b, xb);
                }
            }
        }
    } else {
        for (uint g = lane; g < (K >> 3); g += 32u) {
            float4 g0a, g0b, u0a, u0b, g1a, g1b, u1a, u1b;
            prim_quant_unpack8<FMT>(wg0, sg0, g, g0a, g0b);
            prim_quant_unpack8<FMT>(wu0, su0, g, u0a, u0b);
            prim_quant_unpack8<FMT>(wg1, sg1, g, g1a, g1b);
            prim_quant_unpack8<FMT>(wu1, su1, g, u1a, u1b);
            for (uint c = 0u; c < cnt; ++c) {
                float4 xa = xs[c][ulong(g) << 1], xb = xs[c][(ulong(g) << 1) + 1ul];
                ag0[c] += dot(g0a, xa) + dot(g0b, xb);
                au0[c] += dot(u0a, xa) + dot(u0b, xb);
                ag1[c] += dot(g1a, xa) + dot(g1b, xb);
                au1[c] += dot(u1a, xa) + dot(u1b, xb);
            }
        }
    }

    for (uint c = 0u; c < cnt; ++c) {
        float g0 = simd_sum(ag0[c]), u0 = simd_sum(au0[c]);
        float g1 = simd_sum(ag1[c]), u1 = simd_sum(au1[c]);
        if constexpr (FMT == 10) {
            g0 *= es.w13_tscale; u0 *= es.w13_tscale;
            g1 *= es.w13_tscale; u1 *= es.w13_tscale;
        }
        uint slot = grp.slots[c];
        if (p.lora_w1_rank != 0u) {
            prim_moe_lora_b_accum(slot, p.top_k, p.inter, j0, has1, p.lora_w1_rank, p.lora_flags, 0u,
                                  p.lora_w1_scale, selected_ids, h1, w1_b, lane, g0, g1);
        }
        if (p.lora_w3_rank != 0u) {
            prim_moe_lora_b_accum(slot, p.top_k, p.inter, j0, has1, p.lora_w3_rank, p.lora_flags, 2u,
                                  p.lora_w3_scale, selected_ids, h3, w3_b, lane, u0, u1);
        }
        if (lane == 0u) {
            float y0 = (p.act_mode == 0u)
                ? (prim_situ(g0, p.beta_gate) * prim_softcap(u0, p.beta_up))
                : ((g0 * prim_sigmoid(g0)) * u0);
            act_out[ulong(slot) * p.inter + j0] = prim_maybe_bf16(y0, p.flags);
            if (has1) {
                float y1 = (p.act_mode == 0u)
                    ? (prim_situ(g1, p.beta_gate) * prim_softcap(u1, p.beta_up))
                    : ((g1 * prim_sigmoid(g1)) * u1);
                act_out[ulong(slot) * p.inter + j1] = prim_maybe_bf16(y1, p.flags);
            }
        }
    }
}

template <int FMT>
inline void prim_moe_w2_grouped_impl(constant PrimMoeParams &p,
                                     device const PrimExpertSlot *selected,
                                     device const float *weights,
                                     device const float *act_in,
                                     device float *slot_out,
                                     device const uint *group_count,
                                     device const PrimMoeGroup *groups,
                                     device const uint *stop,
                                     uint2 tgid, uint sg, uint lane) {
    if (*stop) return;
    uint row0 = (tgid.x * 4u + sg) * 2u, row1 = row0 + 1u, gi = tgid.y;
    if (row0 >= p.hidden || gi >= *group_count) return;
    bool has1 = row1 < p.hidden;
    PrimMoeGroup grp = groups[gi];
    uint cnt = grp.count;
    if (cnt == 0u) return;
    PrimExpertSlot es = selected[grp.slots[0]];
    if (es.w2_addr == 0ul) return;

    uint K = p.inter;
    device const uchar *w_base = reinterpret_cast<device const uchar *>(es.w2_addr);
    ulong ws = quant_row_stride_bytes<FMT>(K), ss = quant_scale_row_stride_bytes<FMT>(K);
    device const uchar *w0 = w_base + ulong(row0) * ws;
    device const uchar *w1 = has1 ? (w0 + ws) : w0;
    device const uchar *s0 = w_base + es.w2_sc_off + ulong(row0) * ss;
    device const uchar *s1 = has1 ? (s0 + ss) : s0;

    device const float4 *xs[4];
    for (uint c = 0u; c < cnt; ++c) {
        xs[c] = reinterpret_cast<device const float4 *>(act_in + ulong(grp.slots[c]) * K);
    }

    float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};
    if constexpr (FMT == 8 || FMT == 10) {
        if ((K & 255u) == 0u) {
            auto w0_2 = reinterpret_cast<device const uint2 *>(w0);
            auto w1_2 = reinterpret_cast<device const uint2 *>(w1);
            uint col = 0u;
            for (; col + 512u <= K; col += 512u) {
                prim_moe_w2_grp_fp4_step<FMT>(col, lane, cnt, xs, w0_2, w1_2, s0, s1, a0, a1);
            }
            if (col + 256u <= K && lane < 16u) {
                prim_moe_w2_grp_fp4_step<FMT>(col, lane, cnt, xs, w0_2, w1_2, s0, s1, a0, a1);
            }
        } else {
            for (uint g = lane; g < (K >> 3); g += 32u) {
                float4 f0a, f0b, f1a, f1b;
                prim_quant_unpack8<FMT>(w0, s0, g, f0a, f0b);
                prim_quant_unpack8<FMT>(w1, s1, g, f1a, f1b);
                for (uint c = 0u; c < cnt; ++c) {
                    float4 xa = xs[c][ulong(g) << 1], xb = xs[c][(ulong(g) << 1) + 1ul];
                    a0[c] += dot(f0a, xa) + dot(f0b, xb);
                    a1[c] += dot(f1a, xa) + dot(f1b, xb);
                }
            }
        }
    } else {
        for (uint g = lane; g < (K >> 3); g += 32u) {
            float4 f0a, f0b, f1a, f1b;
            prim_quant_unpack8<FMT>(w0, s0, g, f0a, f0b);
            prim_quant_unpack8<FMT>(w1, s1, g, f1a, f1b);
            for (uint c = 0u; c < cnt; ++c) {
                float4 xa = xs[c][ulong(g) << 1], xb = xs[c][(ulong(g) << 1) + 1ul];
                a0[c] += dot(f0a, xa) + dot(f0b, xb);
                a1[c] += dot(f1a, xa) + dot(f1b, xb);
            }
        }
    }

    for (uint c = 0u; c < cnt; ++c) {
        float v0 = simd_sum(a0[c]), v1 = simd_sum(a1[c]);
        if constexpr (FMT == 10) { v0 *= es.w2_tscale; v1 *= es.w2_tscale; }
        if (lane == 0u) {
            uint slot = grp.slots[c];
            float wt = weights[slot];
            slot_out[ulong(slot) * p.hidden + row0] = v0 * wt;
            if (has1) slot_out[ulong(slot) * p.hidden + row1] = v1 * wt;
        }
    }
}

kernel void prim_moe_w2_reduce(constant PrimMoeParams &p [[buffer(0)]],
                               device const float *slot_out [[buffer(1)]],
                               device float *out [[buffer(2)]],
                               device const uint *stop [[buffer(3)]],
                               uint2 tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    uint row = tgid.x * 256u + tid, tok = tgid.y;
    if (*stop || row >= p.hidden || tok >= p.tokens) return;
    float total = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        total += slot_out[ulong(tok * p.top_k + k) * p.hidden + row];
    }
    out[ulong(tok) * p.hidden + row] = prim_maybe_bf16(total, p.flags);
}

#define DEFINE_PRIM_MOE_W13(NAME, FMT)                                                \
kernel void NAME(constant PrimMoeParams &p [[buffer(0)]],                             \
                 device const PrimExpertSlot *selected [[buffer(1)]],                 \
                 device const float *x_in [[buffer(2)]],                              \
                 device float *act_out [[buffer(3)]],                                 \
                 device const uint *selected_ids [[buffer(4)]],                       \
                 device const float *h1 [[buffer(5)]],                                \
                 device const bfloat *w1_b [[buffer(6)]],                             \
                 device const float *h3 [[buffer(7)]],                                \
                 device const bfloat *w3_b [[buffer(8)]],                             \
                 device const uint *stop [[buffer(9)]],                               \
                 uint2 tgid [[threadgroup_position_in_grid]],                         \
                 uint sg [[simdgroup_index_in_threadgroup]],                          \
                 uint nsgs [[simdgroups_per_threadgroup]],                            \
                 uint lane [[thread_index_in_simdgroup]]) {                           \
    prim_moe_w13_impl<FMT>(p, selected, x_in, act_out, selected_ids,                  \
                           h1, w1_b, h3, w3_b, stop, tgid, sg, nsgs, lane);           \
}
#define DEFINE_PRIM_MOE_W13_GROUPED(NAME, FMT)                                        \
kernel void NAME(constant PrimMoeParams &p [[buffer(0)]],                             \
                 device const PrimExpertSlot *selected [[buffer(1)]],                 \
                 device const float *x_in [[buffer(2)]],                              \
                 device float *act_out [[buffer(3)]],                                 \
                 device const uint *selected_ids [[buffer(4)]],                       \
                 device const float *h1 [[buffer(5)]],                                \
                 device const bfloat *w1_b [[buffer(6)]],                             \
                 device const float *h3 [[buffer(7)]],                                \
                 device const bfloat *w3_b [[buffer(8)]],                             \
                 device const uint *group_count [[buffer(9)]],                        \
                 device const PrimMoeGroup *groups [[buffer(10)]],                    \
                 device const uint *stop [[buffer(11)]],                              \
                 uint2 tgid [[threadgroup_position_in_grid]],                         \
                 uint sg [[simdgroup_index_in_threadgroup]],                          \
                 uint nsgs [[simdgroups_per_threadgroup]],                            \
                 uint lane [[thread_index_in_simdgroup]]) {                           \
    prim_moe_w13_grouped_impl<FMT>(p, selected, x_in, act_out, selected_ids,          \
                                   h1, w1_b, h3, w3_b, group_count, groups, stop,     \
                                   tgid, sg, nsgs, lane);                             \
}
#define DEFINE_PRIM_MOE_W2(NAME, FMT)                                                 \
kernel void NAME(constant PrimMoeParams &p [[buffer(0)]],                             \
                 device const PrimExpertSlot *selected [[buffer(1)]],                 \
                 device const float *weights [[buffer(2)]],                           \
                 device const float *act_in [[buffer(3)]],                            \
                 device float *out [[buffer(4)]],                                     \
                 device const uint *stop [[buffer(5)]],                               \
                 uint2 group [[threadgroup_position_in_grid]],                        \
                 uint lane [[thread_index_in_simdgroup]],                             \
                 uint sg [[simdgroup_index_in_threadgroup]]) {                        \
    threadgroup float partials[16];                                                   \
    prim_moe_w2_impl<FMT>(p, selected, weights, act_in, out, stop, partials, group, lane, sg); \
}
#define DEFINE_PRIM_MOE_W2_GROUPED(NAME, FMT)                                         \
kernel void NAME(constant PrimMoeParams &p [[buffer(0)]],                             \
                 device const PrimExpertSlot *selected [[buffer(1)]],                 \
                 device const float *weights [[buffer(2)]],                           \
                 device const float *act_in [[buffer(3)]],                            \
                 device float *slot_out [[buffer(4)]],                                \
                 device const uint *group_count [[buffer(5)]],                        \
                 device const PrimMoeGroup *groups [[buffer(6)]],                     \
                 device const uint *stop [[buffer(7)]],                               \
                 uint2 tgid [[threadgroup_position_in_grid]],                         \
                 uint sg [[simdgroup_index_in_threadgroup]],                          \
                 uint lane [[thread_index_in_simdgroup]]) {                           \
    prim_moe_w2_grouped_impl<FMT>(p, selected, weights, act_in, slot_out,             \
                                  group_count, groups, stop, tgid, sg, lane);         \
}

DEFINE_PRIM_MOE_W13(prim_moe_w13_nvfp4, 10)
DEFINE_PRIM_MOE_W13(prim_moe_w13_mxfp8,  7)
DEFINE_PRIM_MOE_W13(prim_moe_w13_mxfp4,  8)
DEFINE_PRIM_MOE_W13(prim_moe_w13_bf16,   1)
DEFINE_PRIM_MOE_W13_GROUPED(prim_moe_w13_grouped_nvfp4, 10)
DEFINE_PRIM_MOE_W13_GROUPED(prim_moe_w13_grouped_mxfp8,  7)
DEFINE_PRIM_MOE_W13_GROUPED(prim_moe_w13_grouped_mxfp4,  8)
DEFINE_PRIM_MOE_W13_GROUPED(prim_moe_w13_grouped_bf16,   1)
DEFINE_PRIM_MOE_W2(prim_moe_w2_nvfp4, 10)
DEFINE_PRIM_MOE_W2(prim_moe_w2_mxfp8,  7)
DEFINE_PRIM_MOE_W2(prim_moe_w2_mxfp4,  8)
DEFINE_PRIM_MOE_W2(prim_moe_w2_bf16,   1)
DEFINE_PRIM_MOE_W2_GROUPED(prim_moe_w2_grouped_nvfp4, 10)
DEFINE_PRIM_MOE_W2_GROUPED(prim_moe_w2_grouped_mxfp8,  7)
DEFINE_PRIM_MOE_W2_GROUPED(prim_moe_w2_grouped_mxfp4,  8)
DEFINE_PRIM_MOE_W2_GROUPED(prim_moe_w2_grouped_bf16,   1)

// 11. Generic Dense & Stacked-MoE BF16 LoRA Primitives (unmerged runtime adapters)
struct PrimLoraParams {
    uint tokens, in_dim, out_dim, rank, flags;
    float scale;
};

kernel void prim_lora_a(constant PrimLoraParams &p [[buffer(0)]],
                        device const float *x [[buffer(1)]],
                        device const bfloat *a [[buffer(2)]],
                        device float *tmp [[buffer(3)]],
                        device const uint *stop [[buffer(4)]],
                        uint2 tgid [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint2 tg_dims [[threads_per_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    uint r = tgid.x, tok = tgid.y;
    if (*stop || r >= p.rank || tok >= p.tokens) return;
    threadgroup float partials[8];
    device const float *xr = x + ulong(tok) * p.in_dim;
    device const bfloat *ar = a + ulong(r) * p.in_dim;
    float acc = 0.0f;
    if ((p.in_dim & 3u) == 0u) {
        uint n4 = p.in_dim >> 2;
        device const float4 *x4 = reinterpret_cast<device const float4 *>(xr);
        device const uint2 *a4 = reinterpret_cast<device const uint2 *>(ar);
        for (uint i = tid; i < n4; i += tg_dims.x) {
            acc += dot(x4[i], float4(as_type<bfloat4>(a4[i])));
        }
    } else {
        for (uint i = tid; i < p.in_dim; i += tg_dims.x) {
            acc = fma(xr[i], float(ar[i]), acc);
        }
    }
    float sum = prim_tg_sum(acc, partials, lane, sg, tg_dims.x);
    if (tid == 0u) tmp[ulong(tok) * p.rank + r] = sum;
}

kernel void prim_lora_b_add(constant PrimLoraParams &p [[buffer(0)]],
                            device const float *tmp [[buffer(1)]],
                            device const bfloat *b [[buffer(2)]],
                            device float *y [[buffer(3)]],
                            device const uint *stop [[buffer(4)]],
                            uint2 tgid [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint o = tgid.x * 4u + sg, tok = tgid.y;
    if (*stop || o >= p.out_dim || tok >= p.tokens) return;
    device const float *tr = tmp + ulong(tok) * p.rank;
    device const bfloat *br = b + ulong(o) * p.rank;
    float acc = 0.0f;
    for (uint r = lane; r < p.rank; r += 32u) {
        acc = fma(tr[r], float(br[r]), acc);
    }
    float delta = simd_sum(acc) * p.scale;
    if (lane == 0u) {
        ulong idx = ulong(tok) * p.out_dim + o;
        y[idx] = prim_maybe_bf16(y[idx] + delta, p.flags);
    }
}

constant uint PRIM_MOE_LORA_SHARED_A    = 1u << 0;
constant uint PRIM_MOE_LORA_PER_SLOT_IN = 1u << 1;

struct PrimMoeLoraAParams {
    uint tokens, top_k, in_dim, rank, flags, pad0;
};

kernel void prim_moe_lora_a(constant PrimMoeLoraAParams &p [[buffer(0)]],
                            device const float *x_in [[buffer(1)]],
                            device const uint *selected_ids [[buffer(2)]],
                            device const bfloat *a_bf16 [[buffer(3)]],
                            device float *h_out [[buffer(4)]],
                            device const uint *stop [[buffer(5)]],
                            uint2 tgid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint2 tg_dims [[threads_per_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    uint r = tgid.x, row = tgid.y;
    bool shared_a = (p.flags & PRIM_MOE_LORA_SHARED_A) != 0u;
    bool per_slot_in = (p.flags & PRIM_MOE_LORA_PER_SLOT_IN) != 0u;
    uint n_rows = (shared_a && !per_slot_in) ? p.tokens : (p.tokens * p.top_k);
    if (*stop || r >= p.rank || row >= n_rows) return;

    threadgroup float partials[8];
    uint x_row = (shared_a && !per_slot_in) ? row : (per_slot_in ? row : (row / p.top_k));
    uint ea = shared_a ? 0u : selected_ids[row];
    device const float *xr = x_in + ulong(x_row) * p.in_dim;
    device const bfloat *ar = a_bf16 + (ulong(ea) * p.rank + r) * p.in_dim;

    float acc = 0.0f;
    if ((p.in_dim & 3u) == 0u) {
        uint n4 = p.in_dim >> 2;
        device const float4 *x4 = reinterpret_cast<device const float4 *>(xr);
        device const uint2 *a4 = reinterpret_cast<device const uint2 *>(ar);
        for (uint i = tid; i < n4; i += tg_dims.x) {
            acc += dot(x4[i], float4(as_type<bfloat4>(a4[i])));
        }
    } else {
        for (uint i = tid; i < p.in_dim; i += tg_dims.x) {
            acc = fma(xr[i], float(ar[i]), acc);
        }
    }
    float sum = prim_tg_sum(acc, partials, lane, sg, tg_dims.x);
    if (tid == 0u) h_out[ulong(row) * p.rank + r] = sum;
}

struct PrimMoeLoraW2Params {
    uint tokens, top_k, hidden, rank, shared_b, flags;
    float scale;
    uint pad0;
};

kernel void prim_moe_lora_w2_add(constant PrimMoeLoraW2Params &p [[buffer(0)]],
                                 device const float *weights [[buffer(1)]],
                                 device const uint *selected_ids [[buffer(2)]],
                                 device const float *h2 [[buffer(3)]],
                                 device const bfloat *w2_b [[buffer(4)]],
                                 device float *out [[buffer(5)]],
                                 device const uint *stop [[buffer(6)]],
                                 uint2 tgid [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    uint row = tgid.x * 4u + sg, tok = tgid.y;
    if (*stop || row >= p.hidden || tok >= p.tokens) return;
    float acc = 0.0f;
    if (p.shared_b) {
        device const bfloat *br = w2_b + ulong(row) * p.rank;
        for (uint r = lane; r < p.rank; r += 32u) {
            float hw = 0.0f;
            for (uint k = 0u; k < p.top_k; ++k) {
                uint slot = tok * p.top_k + k;
                hw = fma(weights[slot], h2[ulong(slot) * p.rank + r], hw);
            }
            acc = fma(hw, float(br[r]), acc);
        }
    } else {
        for (uint k = 0u; k < p.top_k; ++k) {
            uint slot = tok * p.top_k + k;
            uint eb = selected_ids[slot];
            float wk = weights[slot];
            device const float *hr = h2 + ulong(slot) * p.rank;
            device const bfloat *br = w2_b + (ulong(eb) * p.hidden + row) * p.rank;
            float dk = 0.0f;
            for (uint r = lane; r < p.rank; r += 32u) {
                dk = fma(hr[r], float(br[r]), dk);
            }
            acc = fma(wk, dk, acc);
        }
    }
    float delta = simd_sum(acc) * p.scale;
    if (lane == 0u) {
        ulong idx = ulong(tok) * p.hidden + row;
        out[idx] = prim_maybe_bf16(out[idx] + delta, p.flags);
    }
}
