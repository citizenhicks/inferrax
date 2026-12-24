// Modular, model-agnostic quantized linear & SwiGLU Metal 4.1 kernels.
//
// Supported weight formats (QuantFormat):
//   0: FP16         (16.00 bpw) — dense half
//   1: BF16         (16.00 bpw) — dense bfloat
//   2: Int8Affine   ( 8.50 bpw) — uint8 + BF16 scale/bias, group 64
//   3: Int8Row      ( 8.00 bpw) — int8  + FP32 per-row scale (2x INT32 NAX at M>=64)
//   4: MxInt8       ( 8.25 bpw) — int8  + UE8M0 block-32 (native Metal 4.1 NAX)
//   5: Int4Affine   ( 4.50 bpw) — uint4 + BF16 scale/bias, group 64
//   6: MxInt4       ( 4.25 bpw) — int4  + UE8M0 block-32 (native Metal 4.1 NAX)
//   7: MxFp8        ( 8.25 bpw) — fp8_e4m3 + UE8M0 block-32 (native Metal 4.1 NAX)
//   8: MxFp4        ( 4.25 bpw) — fp4_e2m1 + UE8M0 block-32 (native Metal 4.1 NAX)
//  9: NvFp8        ( 8.00 bpw) — fp8_e4m3 + FP32 per-row scale (native Metal 4.1 NAX)
// 10: NvFp4        ( 4.50 bpw) — fp4_e2m1 + fp8_e4m3 block-16 + FP32 tensor scale
// 11: Int4Row      ( 4.00 bpw) — int4b + FP32 per-row scale (90-TOPS W4A8 INT8xINT4->INT32 NAX!)

#if __METAL_VERSION__ >= 410 && defined(__HAVE_PACKED_NUMERIC__)
#include <metal_packed_numeric>
#endif

constant uint QUANT_M_TILE [[function_constant(2)]];
constant bool QUANT_X_F16 [[function_constant(3)]];
constant bool QUANT_K_TAIL256 [[function_constant(4)]];

struct QuantMatParams {
    uint M;
    uint N;
    uint K;
    uint x_f16;
    uint out_f16;
    uint splits;
    float tensor_scale;
    float tensor_scale_b; // secondary scale (e.g. up_proj in fused SwiGLU)
    ulong stop_addr;      // optional GPU address of uint stop flag (0 = disabled)
    float clamp_scale;    // optional fused Mistral 5 clamped squared ReLU (0 = disabled)
    uint pad0;
};

inline bool quant_stopped(constant QuantMatParams &p) {
    return p.stop_addr != 0ul && *reinterpret_cast<device const uint *>(p.stop_addr) != 0u;
}

inline float quant_maybe_clamp(float v, float clamp_scale) {
    if (clamp_scale == 0.0f) return v;
    if (v <= 0.0f) return 0.0f;
    float t = clamp_scale * tanh(v / clamp_scale);
    return t * t;
}

inline float quant_ue8m0_to_float(uchar e) {
    return e == 0 ? 5.87747175e-39f : as_type<float>(uint(e) << 23);
}

// 32-byte L0 constant tables for exact OCP FP4 E2M1 and signed INT4 decode.
constant half kQuantFp4E2M1[16] = {
    half(0.0f), half(0.5f), half(1.0f), half(1.5f), half(2.0f), half(3.0f), half(4.0f), half(6.0f),
    half(-0.0f), half(-0.5f), half(-1.0f), half(-1.5f), half(-2.0f), half(-3.0f), half(-4.0f), half(-6.0f)
};

constant half kQuantI4[16] = {
    half(0.0f), half(1.0f), half(2.0f), half(3.0f), half(4.0f), half(5.0f), half(6.0f), half(7.0f),
    half(-8.0f), half(-7.0f), half(-6.0f), half(-5.0f), half(-4.0f), half(-3.0f), half(-2.0f), half(-1.0f)
};

// 512-byte L0 constant table for exact OCP FP8 E4M3FN -> half (1 load vs 9 ALU ops).
constant half kQuantFp8E4M3[256] = {
    half(0.0f), half(0.001953125f), half(0.00390625f), half(0.005859375f), half(0.0078125f), half(0.009765625f), half(0.01171875f), half(0.013671875f),
    half(0.015625f), half(0.017578125f), half(0.01953125f), half(0.021484375f), half(0.0234375f), half(0.025390625f), half(0.02734375f), half(0.029296875f),
    half(0.03125f), half(0.03515625f), half(0.0390625f), half(0.04296875f), half(0.046875f), half(0.05078125f), half(0.0546875f), half(0.05859375f),
    half(0.0625f), half(0.0703125f), half(0.078125f), half(0.0859375f), half(0.09375f), half(0.1015625f), half(0.109375f), half(0.1171875f),
    half(0.125f), half(0.140625f), half(0.15625f), half(0.171875f), half(0.1875f), half(0.203125f), half(0.21875f), half(0.234375f),
    half(0.25f), half(0.28125f), half(0.3125f), half(0.34375f), half(0.375f), half(0.40625f), half(0.4375f), half(0.46875f),
    half(0.5f), half(0.5625f), half(0.625f), half(0.6875f), half(0.75f), half(0.8125f), half(0.875f), half(0.9375f),
    half(1.0f), half(1.125f), half(1.25f), half(1.375f), half(1.5f), half(1.625f), half(1.75f), half(1.875f),
    half(2.0f), half(2.25f), half(2.5f), half(2.75f), half(3.0f), half(3.25f), half(3.5f), half(3.75f),
    half(4.0f), half(4.5f), half(5.0f), half(5.5f), half(6.0f), half(6.5f), half(7.0f), half(7.5f),
    half(8.0f), half(9.0f), half(10.0f), half(11.0f), half(12.0f), half(13.0f), half(14.0f), half(15.0f),
    half(16.0f), half(18.0f), half(20.0f), half(22.0f), half(24.0f), half(26.0f), half(28.0f), half(30.0f),
    half(32.0f), half(36.0f), half(40.0f), half(44.0f), half(48.0f), half(52.0f), half(56.0f), half(60.0f),
    half(64.0f), half(72.0f), half(80.0f), half(88.0f), half(96.0f), half(104.0f), half(112.0f), half(120.0f),
    half(128.0f), half(144.0f), half(160.0f), half(176.0f), half(192.0f), half(208.0f), half(224.0f), half(240.0f),
    half(256.0f), half(288.0f), half(320.0f), half(352.0f), half(384.0f), half(416.0f), half(448.0f), half(448.0f),
    half(-0.0f), half(-0.001953125f), half(-0.00390625f), half(-0.005859375f), half(-0.0078125f), half(-0.009765625f), half(-0.01171875f), half(-0.013671875f),
    half(-0.015625f), half(-0.017578125f), half(-0.01953125f), half(-0.021484375f), half(-0.0234375f), half(-0.025390625f), half(-0.02734375f), half(-0.029296875f),
    half(-0.03125f), half(-0.03515625f), half(-0.0390625f), half(-0.04296875f), half(-0.046875f), half(-0.05078125f), half(-0.0546875f), half(-0.05859375f),
    half(-0.0625f), half(-0.0703125f), half(-0.078125f), half(-0.0859375f), half(-0.09375f), half(-0.1015625f), half(-0.109375f), half(-0.1171875f),
    half(-0.125f), half(-0.140625f), half(-0.15625f), half(-0.171875f), half(-0.1875f), half(-0.203125f), half(-0.21875f), half(-0.234375f),
    half(-0.25f), half(-0.28125f), half(-0.3125f), half(-0.34375f), half(-0.375f), half(-0.40625f), half(-0.4375f), half(-0.46875f),
    half(-0.5f), half(-0.5625f), half(-0.625f), half(-0.6875f), half(-0.75f), half(-0.8125f), half(-0.875f), half(-0.9375f),
    half(-1.0f), half(-1.125f), half(-1.25f), half(-1.375f), half(-1.5f), half(-1.625f), half(-1.75f), half(-1.875f),
    half(-2.0f), half(-2.25f), half(-2.5f), half(-2.75f), half(-3.0f), half(-3.25f), half(-3.5f), half(-3.75f),
    half(-4.0f), half(-4.5f), half(-5.0f), half(-5.5f), half(-6.0f), half(-6.5f), half(-7.0f), half(-7.5f),
    half(-8.0f), half(-9.0f), half(-10.0f), half(-11.0f), half(-12.0f), half(-13.0f), half(-14.0f), half(-15.0f),
    half(-16.0f), half(-18.0f), half(-20.0f), half(-22.0f), half(-24.0f), half(-26.0f), half(-28.0f), half(-30.0f),
    half(-32.0f), half(-36.0f), half(-40.0f), half(-44.0f), half(-48.0f), half(-52.0f), half(-56.0f), half(-60.0f),
    half(-64.0f), half(-72.0f), half(-80.0f), half(-88.0f), half(-96.0f), half(-104.0f), half(-112.0f), half(-120.0f),
    half(-128.0f), half(-144.0f), half(-160.0f), half(-176.0f), half(-192.0f), half(-208.0f), half(-224.0f), half(-240.0f),
    half(-256.0f), half(-288.0f), half(-320.0f), half(-352.0f), half(-384.0f), half(-416.0f), half(-448.0f), half(-448.0f)
};

inline half4 quant_decode_fp4_u16(ushort packed) {
    return half4(kQuantFp4E2M1[packed & 15u],
                 kQuantFp4E2M1[(packed >> 4) & 15u],
                 kQuantFp4E2M1[(packed >> 8) & 15u],
                 kQuantFp4E2M1[(packed >> 12) & 15u]);
}

inline half4 quant_decode_i4_u16(ushort packed) {
    return half4(kQuantI4[packed & 15u],
                 kQuantI4[(packed >> 4) & 15u],
                 kQuantI4[(packed >> 8) & 15u],
                 kQuantI4[(packed >> 12) & 15u]);
}

inline half4 quant_decode_u4_u16(ushort packed) {
    return half4(half(packed & 15u),
                 half((packed >> 4) & 15u),
                 half((packed >> 8) & 15u),
                 half((packed >> 12) & 15u));
}

inline half quant_decode_fp8_e4m3(uchar b) {
    return kQuantFp8E4M3[b];
}

inline half4 quant_decode_fp8_u32(uint packed) {
    return half4(kQuantFp8E4M3[packed & 255u],
                 kQuantFp8E4M3[(packed >> 8) & 255u],
                 kQuantFp8E4M3[(packed >> 16) & 255u],
                 kQuantFp8E4M3[packed >> 24]);
}

inline half4 quant_load_x_h4(device const uchar *A, ulong elem_off) {
    if (QUANT_X_F16) {
        return *reinterpret_cast<device const half4 *>(
            reinterpret_cast<device const half *>(A) + elem_off);
    }
    return half4(*reinterpret_cast<device const float4 *>(
        reinterpret_cast<device const float *>(A) + elem_off));
}

inline float4 quant_load_x_f4_dyn(device const uchar *A, ulong elem_off, uint x_f16) {
    if (x_f16 != 0u) {
        return float4(*reinterpret_cast<device const half4 *>(
            reinterpret_cast<device const half *>(A) + elem_off));
    }
    return *reinterpret_cast<device const float4 *>(
        reinterpret_cast<device const float *>(A) + elem_off);
}

// Compile-time branchless activation load for SIMT / SwiGLU kernels via QUANT_X_F16.
inline float4 quant_load_x_f4(device const uchar *A, ulong elem_off) {
    if (QUANT_X_F16) {
        return float4(*reinterpret_cast<device const half4 *>(
            reinterpret_cast<device const half *>(A) + elem_off));
    }
    return *reinterpret_cast<device const float4 *>(
        reinterpret_cast<device const float *>(A) + elem_off);
}

inline void quant_store_y(device uchar *C, ulong elem_off, float v, uint out_f16) {
    if (out_f16 != 0u) {
        reinterpret_cast<device half *>(C)[elem_off] = half(clamp(v, -65504.0f, 65504.0f));
    } else {
        reinterpret_cast<device float *>(C)[elem_off] = v;
    }
}

inline float quant_silu(float x) {
    return x / (1.0f + exp(-x));
}

// ============================================================================
// 1. UNIFIED 8-ELEMENT COALESCED SIMT DECODER & GEMV/GEMM KERNELS (M = 1..8)
//    - 128B (4-bit) / 256B (8-bit) / 512B (16-bit) exact cacheline coalescing
//    - 2x software-pipelined prefetch loop for DRAM MLP with zero spills
//    - 2x-rate half4 dot for 4-bit/FP16 with FP32 outer accumulator (zero overflow)
//    - Compile-time branchless QUANT_X_F16 + dynamic nsgs occupancy scaling
// ============================================================================

template <int FMT>
inline ulong quant_row_stride_bytes(uint K) {
    if constexpr (FMT == 0 || FMT == 1) return ulong(K) * 2ul;
    else if constexpr (FMT == 5 || FMT == 6 || FMT == 8 || FMT == 10 || FMT == 11) return ulong(K) >> 1;
    else return ulong(K);
}

template <int FMT>
inline ulong quant_scale_row_stride_bytes(uint K) {
    if constexpr (FMT == 2 || FMT == 5) return ulong(K >> 6) * 2ul;
    else if constexpr (FMT == 4 || FMT == 6 || FMT == 7 || FMT == 8) return ulong(K >> 5);
    else if constexpr (FMT == 10) return ulong(K >> 4);
    else return 0ul;
}

template <int FMT>
inline uint4 quant_fetch8(device const uchar *w_row, uint g) {
    if constexpr (FMT == 0 || FMT == 1) {
        return reinterpret_cast<device const uint4 *>(w_row)[g];
    } else if constexpr (FMT == 5 || FMT == 6 || FMT == 8 || FMT == 10 || FMT == 11) {
        uint pk = reinterpret_cast<device const uint *>(w_row)[g];
        return uint4(pk, 0u, 0u, 0u);
    } else {
        uint2 pk = reinterpret_cast<device const uint2 *>(w_row)[g];
        return uint4(pk.x, pk.y, 0u, 0u);
    }
}

template <int FMT>
inline void quant_unpack8_f32(uint4 raw, device const uchar *s_row, device const uchar *b_row,
                              uint g, thread float4 &lo, thread float4 &hi) {
    if constexpr (FMT == 0) {
        lo = float4(as_type<half4>(raw.xy));
        hi = float4(as_type<half4>(raw.zw));
    } else if constexpr (FMT == 1) {
        lo = float4(as_type<bfloat4>(raw.xy));
        hi = float4(as_type<bfloat4>(raw.zw));
    } else if constexpr (FMT == 2) {
        uint bg = g >> 3;
        float sc = float(reinterpret_cast<device const bfloat *>(s_row)[bg]);
        float bi = float(reinterpret_cast<device const bfloat *>(b_row)[bg]);
        lo = float4(as_type<uchar4>(raw.x)) * sc + bi;
        hi = float4(as_type<uchar4>(raw.y)) * sc + bi;
    } else if constexpr (FMT == 3) {
        lo = float4(as_type<char4>(raw.x));
        hi = float4(as_type<char4>(raw.y));
    } else if constexpr (FMT == 4) {
        float sc = quant_ue8m0_to_float(s_row[g >> 2]);
        lo = float4(as_type<char4>(raw.x)) * sc;
        hi = float4(as_type<char4>(raw.y)) * sc;
    } else if constexpr (FMT == 5) {
        uint bg = g >> 3;
        float sc = float(reinterpret_cast<device const bfloat *>(s_row)[bg]);
        float bi = float(reinterpret_cast<device const bfloat *>(b_row)[bg]);
        lo = float4(quant_decode_u4_u16(ushort(raw.x))) * sc + bi;
        hi = float4(quant_decode_u4_u16(ushort(raw.x >> 16))) * sc + bi;
    } else if constexpr (FMT == 6) {
        float sc = quant_ue8m0_to_float(s_row[g >> 2]);
        lo = float4(quant_decode_i4_u16(ushort(raw.x))) * sc;
        hi = float4(quant_decode_i4_u16(ushort(raw.x >> 16))) * sc;
    } else if constexpr (FMT == 7) {
        float sc = quant_ue8m0_to_float(s_row[g >> 2]);
        lo = float4(quant_decode_fp8_u32(raw.x)) * sc;
        hi = float4(quant_decode_fp8_u32(raw.y)) * sc;
    } else if constexpr (FMT == 8) {
        float sc = quant_ue8m0_to_float(s_row[g >> 2]);
        lo = float4(quant_decode_fp4_u16(ushort(raw.x))) * sc;
        hi = float4(quant_decode_fp4_u16(ushort(raw.x >> 16))) * sc;
    } else if constexpr (FMT == 9) {
        lo = float4(quant_decode_fp8_u32(raw.x));
        hi = float4(quant_decode_fp8_u32(raw.y));
    } else if constexpr (FMT == 10) {
        float sc = float(quant_decode_fp8_e4m3(s_row[g >> 1]));
        lo = float4(quant_decode_fp4_u16(ushort(raw.x))) * sc;
        hi = float4(quant_decode_fp4_u16(ushort(raw.x >> 16))) * sc;
    } else {
        lo = float4(quant_decode_i4_u16(ushort(raw.x)));
        hi = float4(quant_decode_i4_u16(ushort(raw.x >> 16)));
    }
}

template <int FMT>
inline void quant_step_pair(device const uchar *A, uint K, uint M, uint m0,
                            uint4 r0, uint4 r1,
                            device const uchar *s0, device const uchar *b0,
                            device const uchar *s1, device const uchar *b1,
                            uint g, thread float *acc0, thread float *acc1) {
    ulong k_off = ulong(g) << 3;
    float4 w0_lo, w0_hi, w1_lo, w1_hi;
    quant_unpack8_f32<FMT>(r0, s0, b0, g, w0_lo, w0_hi);
    quant_unpack8_f32<FMT>(r1, s1, b1, g, w1_lo, w1_hi);
    #pragma clang loop unroll(full)
    for (uint r = 0; r < QUANT_M_TILE; ++r) {
        uint mr = min(m0 + r, M - 1);
        ulong ao = ulong(mr) * K + k_off;
        float4 xlo = quant_load_x_f4(A, ao);
        float4 xhi = quant_load_x_f4(A, ao + 4);
        acc0[r] += dot(w0_lo, xlo) + dot(w0_hi, xhi);
        acc1[r] += dot(w1_lo, xlo) + dot(w1_hi, xhi);
    }
}

template <int FMT>
inline void quant_simt_pair_impl(device const uchar *A,
                                 device const uchar *W,
                                 device const uchar *S,
                                 device const uchar *B,
                                 device uchar *C,
                                 constant QuantMatParams &p,
                                 uint2 tgid, uint sgid, uint nsgs, uint lane) {
    uint row0 = (tgid.x * nsgs + sgid) * 2;
    uint row1 = row0 + 1;
    uint m0 = tgid.y * QUANT_M_TILE;
    if (quant_stopped(p) || row0 >= p.N) return;
    bool has1 = row1 < p.N;
    uint K = p.K;
    uint groups8 = K >> 3;
    ulong w_stride = quant_row_stride_bytes<FMT>(K);
    ulong s_stride = quant_scale_row_stride_bytes<FMT>(K);
    device const uchar *w0 = W + ulong(row0) * w_stride;
    device const uchar *w1 = has1 ? (W + ulong(row1) * w_stride) : w0;
    device const uchar *s0 = S + ulong(row0) * s_stride;
    device const uchar *s1 = has1 ? (S + ulong(row1) * s_stride) : s0;
    device const uchar *b0 = B + ulong(row0) * s_stride;
    device const uchar *b1 = has1 ? (B + ulong(row1) * s_stride) : b0;

    float acc0[8], acc1[8];
    for (uint r = 0; r < QUANT_M_TILE; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

    uint g = lane;
    for (; g + 32 < groups8; g += 64) {
        uint4 r0_a = quant_fetch8<FMT>(w0, g);
        uint4 r1_a = quant_fetch8<FMT>(w1, g);
        uint4 r0_b = quant_fetch8<FMT>(w0, g + 32);
        uint4 r1_b = quant_fetch8<FMT>(w1, g + 32);
        quant_step_pair<FMT>(A, K, p.M, m0, r0_a, r1_a, s0, b0, s1, b1, g, acc0, acc1);
        quant_step_pair<FMT>(A, K, p.M, m0, r0_b, r1_b, s0, b0, s1, b1, g + 32, acc0, acc1);
    }
    for (; g < groups8; g += 32) {
        uint4 r0 = quant_fetch8<FMT>(w0, g);
        uint4 r1 = quant_fetch8<FMT>(w1, g);
        quant_step_pair<FMT>(A, K, p.M, m0, r0, r1, s0, b0, s1, b1, g, acc0, acc1);
    }

    float post0 = 1.0f, post1 = 1.0f;
    if constexpr (FMT == 3 || FMT == 9 || FMT == 11) {
        device const float *sf = reinterpret_cast<device const float *>(S);
        post0 = sf[row0];
        post1 = has1 ? sf[row1] : post0;
    } else if constexpr (FMT == 10) {
        post0 = p.tensor_scale;
        post1 = p.tensor_scale;
    }
    for (uint r = 0; r < QUANT_M_TILE; ++r) {
        float y0 = quant_maybe_clamp(simd_sum(acc0[r]) * post0, p.clamp_scale);
        float y1 = quant_maybe_clamp(simd_sum(acc1[r]) * post1, p.clamp_scale);
        if (lane == 0 && m0 + r < p.M) {
            quant_store_y(C, ulong(m0 + r) * p.N + row0, y0, p.out_f16);
            if (has1) quant_store_y(C, ulong(m0 + r) * p.N + row1, y1, p.out_f16);
        }
    }
}

// ============================================================================
// 1b. HIGH-BANDWIDTH 4-ROW-PER-SIMD, 16-ELEM/LANE (512 COLS/ITER) SIMT KERNELS
//     - Exact 256B (4-bit) / 512B (8-bit) / 1024B (16-bit) warp coalescing
//     - NVFP4: 16 elems/lane = exact 1 group -> ZERO duplicate scale loads!
//     - 4 rows share activation loads + scales applied ONCE per 16 weights
//     - Hoisted weight decode across M = 2..4 (MTP verification!)
//     - Fused optional Mistral 5 clamped squared ReLU (zero extra dispatch!)
// ============================================================================

template <int FMT>
inline void quant_q512_unpack16_h4(uint2 pk, thread half4 &w0, thread half4 &w1,
                                   thread half4 &w2, thread half4 &w3) {
    if constexpr (FMT == 8 || FMT == 10) {
        w0 = quant_decode_fp4_u16(ushort(pk.x));
        w1 = quant_decode_fp4_u16(ushort(pk.x >> 16));
        w2 = quant_decode_fp4_u16(ushort(pk.y));
        w3 = quant_decode_fp4_u16(ushort(pk.y >> 16));
    } else if constexpr (FMT == 6 || FMT == 11) {
        w0 = quant_decode_i4_u16(ushort(pk.x));
        w1 = quant_decode_i4_u16(ushort(pk.x >> 16));
        w2 = quant_decode_i4_u16(ushort(pk.y));
        w3 = quant_decode_i4_u16(ushort(pk.y >> 16));
    } else {
        w0 = quant_decode_u4_u16(ushort(pk.x));
        w1 = quant_decode_u4_u16(ushort(pk.x >> 16));
        w2 = quant_decode_u4_u16(ushort(pk.y));
        w3 = quant_decode_u4_u16(ushort(pk.y >> 16));
    }
}

template <int FMT>
inline void quant_q512_unpack16_8b_f4(uint4 pk, thread float4 &w0, thread float4 &w1,
                                      thread float4 &w2, thread float4 &w3) {
    if constexpr (FMT == 2) {
        w0 = float4(as_type<uchar4>(pk.x));
        w1 = float4(as_type<uchar4>(pk.y));
        w2 = float4(as_type<uchar4>(pk.z));
        w3 = float4(as_type<uchar4>(pk.w));
    } else if constexpr (FMT == 3 || FMT == 4) {
        w0 = float4(as_type<char4>(pk.x));
        w1 = float4(as_type<char4>(pk.y));
        w2 = float4(as_type<char4>(pk.z));
        w3 = float4(as_type<char4>(pk.w));
    } else {
        w0 = float4(quant_decode_fp8_u32(pk.x));
        w1 = float4(quant_decode_fp8_u32(pk.y));
        w2 = float4(quant_decode_fp8_u32(pk.z));
        w3 = float4(quant_decode_fp8_u32(pk.w));
    }
}

template <int FMT>
inline void quant_q512_4b_step(device const uchar *A, uint K, uint M, uint m0, uint col, uint lane,
                               device const uint2 *w0, device const uint2 *w1,
                               device const uint2 *w2, device const uint2 *w3,
                               device const uchar *s0, device const uchar *s1,
                               device const uchar *s2, device const uchar *s3,
                               thread float (&acc)[4][4]) {
    uint wi = (col >> 4) + lane;
    ulong k_off = ulong(col) + ulong(lane) * 16ul;
    uint2 p0 = w0[wi], p1 = w1[wi], p2 = w2[wi], p3 = w3[wi];
    float sc0 = 1.0f, sc1 = 1.0f, sc2 = 1.0f, sc3 = 1.0f;
    if constexpr (FMT == 10) {
        sc0 = float(kQuantFp8E4M3[s0[wi]]);
        sc1 = float(kQuantFp8E4M3[s1[wi]]);
        sc2 = float(kQuantFp8E4M3[s2[wi]]);
        sc3 = float(kQuantFp8E4M3[s3[wi]]);
    } else if constexpr (FMT == 6 || FMT == 8) {
        uint gi = (col >> 5) + (lane >> 1);
        sc0 = quant_ue8m0_to_float(s0[gi]);
        sc1 = quant_ue8m0_to_float(s1[gi]);
        sc2 = quant_ue8m0_to_float(s2[gi]);
        sc3 = quant_ue8m0_to_float(s3[gi]);
    }
    if (QUANT_M_TILE == 1u) {
        ulong ao = ulong(m0) * K + k_off;
        float4 xa = quant_load_x_f4(A, ao);
        float4 xb = quant_load_x_f4(A, ao + 4);
        float4 xc = quant_load_x_f4(A, ao + 8);
        float4 xd = quant_load_x_f4(A, ao + 12);
        half4 wa, wb, wc, wd;
        quant_q512_unpack16_h4<FMT>(p0, wa, wb, wc, wd);
        float d0 = dot(float4(wa), xa) + dot(float4(wb), xb) + dot(float4(wc), xc) + dot(float4(wd), xd);
        quant_q512_unpack16_h4<FMT>(p1, wa, wb, wc, wd);
        float d1 = dot(float4(wa), xa) + dot(float4(wb), xb) + dot(float4(wc), xc) + dot(float4(wd), xd);
        quant_q512_unpack16_h4<FMT>(p2, wa, wb, wc, wd);
        float d2 = dot(float4(wa), xa) + dot(float4(wb), xb) + dot(float4(wc), xc) + dot(float4(wd), xd);
        quant_q512_unpack16_h4<FMT>(p3, wa, wb, wc, wd);
        float d3 = dot(float4(wa), xa) + dot(float4(wb), xb) + dot(float4(wc), xc) + dot(float4(wd), xd);
        if constexpr (FMT == 11) {
            acc[0][0] += d0; acc[0][1] += d1; acc[0][2] += d2; acc[0][3] += d3;
        } else {
            acc[0][0] = fma(d0, sc0, acc[0][0]);
            acc[0][1] = fma(d1, sc1, acc[0][1]);
            acc[0][2] = fma(d2, sc2, acc[0][2]);
            acc[0][3] = fma(d3, sc3, acc[0][3]);
        }
    } else {
        uint2 ps[4] = {p0, p1, p2, p3};
        float scs[4] = {sc0, sc1, sc2, sc3};
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) {
            half4 wa, wb, wc, wd;
            quant_q512_unpack16_h4<FMT>(ps[r], wa, wb, wc, wd);
            float4 fa = float4(wa), fb = float4(wb), fc = float4(wc), fd = float4(wd);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < QUANT_M_TILE; ++i) {
                uint mr = min(m0 + i, M - 1);
                ulong ao = ulong(mr) * K + k_off;
                float d = dot(fa, quant_load_x_f4(A, ao))
                        + dot(fb, quant_load_x_f4(A, ao + 4))
                        + dot(fc, quant_load_x_f4(A, ao + 8))
                        + dot(fd, quant_load_x_f4(A, ao + 12));
                if constexpr (FMT == 11) acc[i][r] += d;
                else acc[i][r] = fma(d, scs[r], acc[i][r]);
            }
        }
    }
}

inline void quant_q512_i4g64_step(device const uchar *A, uint K, uint M, uint m0, uint col, uint lane,
                                  ulong p_stride,
                                  device const uint2 *w0, device const uint2 *w1,
                                  device const uint2 *w2, device const uint2 *w3,
                                  device const bfloat *s0, device const bfloat *b0,
                                  thread float (&acc)[4][4]) {
    uint wi = (col >> 4) + lane;
    uint gi = (col >> 6) + (lane >> 2);
    ulong k_off = ulong(col) + ulong(lane) * 16ul;
    uint2 ps[4] = {w0[wi], w1[wi], w2[wi], w3[wi]};
    float scs[4] = {float(s0[gi]), float(s0[p_stride + gi]), float(s0[2u * p_stride + gi]), float(s0[3u * p_stride + gi])};
    float bis[4] = {float(b0[gi]), float(b0[p_stride + gi]), float(b0[2u * p_stride + gi]), float(b0[3u * p_stride + gi])};
    float sx[4];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < QUANT_M_TILE; ++i) {
        uint mr = min(m0 + i, M - 1);
        ulong ao = ulong(mr) * K + k_off;
        float4 xa = quant_load_x_f4(A, ao);
        float4 xb = quant_load_x_f4(A, ao + 4);
        float4 xc = quant_load_x_f4(A, ao + 8);
        float4 xd = quant_load_x_f4(A, ao + 12);
        sx[i] = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w))
              + ((xc.x + xc.y) + (xc.z + xc.w)) + ((xd.x + xd.y) + (xd.z + xd.w));
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 4; ++r) {
        half4 wa, wb, wc, wd;
        quant_q512_unpack16_h4<5>(ps[r], wa, wb, wc, wd);
        float4 fa = float4(wa), fb = float4(wb), fc = float4(wc), fd = float4(wd);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < QUANT_M_TILE; ++i) {
            uint mr = min(m0 + i, M - 1);
            ulong ao = ulong(mr) * K + k_off;
            float d = dot(fa, quant_load_x_f4(A, ao))
                    + dot(fb, quant_load_x_f4(A, ao + 4))
                    + dot(fc, quant_load_x_f4(A, ao + 8))
                    + dot(fd, quant_load_x_f4(A, ao + 12));
            acc[i][r] = fma(d, scs[r], fma(sx[i], bis[r], acc[i][r]));
        }
    }
}

template <int FMT>
inline void quant_q512_8b_step(device const uchar *A, uint K, uint M, uint m0, uint col, uint lane,
                               ulong p_stride,
                               device const uint4 *w0, device const uint4 *w1,
                               device const uint4 *w2, device const uint4 *w3,
                               device const uchar *s0, device const uchar *s1,
                               device const uchar *s2, device const uchar *s3,
                               device const bfloat *sb0, device const bfloat *bb0,
                               thread float (&acc)[4][4]) {
    uint wi = (col >> 4) + lane;
    ulong k_off = ulong(col) + ulong(lane) * 16ul;
    uint4 p0 = w0[wi], p1 = w1[wi], p2 = w2[wi], p3 = w3[wi];
    float sc0 = 1.0f, sc1 = 1.0f, sc2 = 1.0f, sc3 = 1.0f;
    float bi0 = 0.0f, bi1 = 0.0f, bi2 = 0.0f, bi3 = 0.0f;
    if constexpr (FMT == 2) {
        uint gi = (col >> 6) + (lane >> 2);
        sc0 = float(sb0[gi]);                 bi0 = float(bb0[gi]);
        sc1 = float(sb0[p_stride + gi]);      bi1 = float(bb0[p_stride + gi]);
        sc2 = float(sb0[2u * p_stride + gi]); bi2 = float(bb0[2u * p_stride + gi]);
        sc3 = float(sb0[3u * p_stride + gi]); bi3 = float(bb0[3u * p_stride + gi]);
    } else if constexpr (FMT == 4 || FMT == 7) {
        uint gi = (col >> 5) + (lane >> 1);
        sc0 = quant_ue8m0_to_float(s0[gi]);
        sc1 = quant_ue8m0_to_float(s1[gi]);
        sc2 = quant_ue8m0_to_float(s2[gi]);
        sc3 = quant_ue8m0_to_float(s3[gi]);
    }
    if (QUANT_M_TILE == 1u) {
        ulong ao = ulong(m0) * K + k_off;
        float4 xa = quant_load_x_f4(A, ao);
        float4 xb = quant_load_x_f4(A, ao + 4);
        float4 xc = quant_load_x_f4(A, ao + 8);
        float4 xd = quant_load_x_f4(A, ao + 12);
        float sx = 0.0f;
        if constexpr (FMT == 2) {
            sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w))
               + ((xc.x + xc.y) + (xc.z + xc.w)) + ((xd.x + xd.y) + (xd.z + xd.w));
        }
        float4 wa, wb, wc, wd;
        quant_q512_unpack16_8b_f4<FMT>(p0, wa, wb, wc, wd);
        float d0 = dot(wa, xa) + dot(wb, xb) + dot(wc, xc) + dot(wd, xd);
        quant_q512_unpack16_8b_f4<FMT>(p1, wa, wb, wc, wd);
        float d1 = dot(wa, xa) + dot(wb, xb) + dot(wc, xc) + dot(wd, xd);
        quant_q512_unpack16_8b_f4<FMT>(p2, wa, wb, wc, wd);
        float d2 = dot(wa, xa) + dot(wb, xb) + dot(wc, xc) + dot(wd, xd);
        quant_q512_unpack16_8b_f4<FMT>(p3, wa, wb, wc, wd);
        float d3 = dot(wa, xa) + dot(wb, xb) + dot(wc, xc) + dot(wd, xd);
        if constexpr (FMT == 3 || FMT == 9) {
            acc[0][0] += d0; acc[0][1] += d1; acc[0][2] += d2; acc[0][3] += d3;
        } else if constexpr (FMT == 2) {
            acc[0][0] = fma(d0, sc0, fma(sx, bi0, acc[0][0]));
            acc[0][1] = fma(d1, sc1, fma(sx, bi1, acc[0][1]));
            acc[0][2] = fma(d2, sc2, fma(sx, bi2, acc[0][2]));
            acc[0][3] = fma(d3, sc3, fma(sx, bi3, acc[0][3]));
        } else {
            acc[0][0] = fma(d0, sc0, acc[0][0]);
            acc[0][1] = fma(d1, sc1, acc[0][1]);
            acc[0][2] = fma(d2, sc2, acc[0][2]);
            acc[0][3] = fma(d3, sc3, acc[0][3]);
        }
    } else {
        uint4 ps[4] = {p0, p1, p2, p3};
        float scs[4] = {sc0, sc1, sc2, sc3};
        float bis[4] = {bi0, bi1, bi2, bi3};
        float sx[4];
        if constexpr (FMT == 2) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < QUANT_M_TILE; ++i) {
                uint mr = min(m0 + i, M - 1);
                ulong ao = ulong(mr) * K + k_off;
                float4 xa = quant_load_x_f4(A, ao);
                float4 xb = quant_load_x_f4(A, ao + 4);
                float4 xc = quant_load_x_f4(A, ao + 8);
                float4 xd = quant_load_x_f4(A, ao + 12);
                sx[i] = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w))
                      + ((xc.x + xc.y) + (xc.z + xc.w)) + ((xd.x + xd.y) + (xd.z + xd.w));
            }
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) {
            float4 wa, wb, wc, wd;
            quant_q512_unpack16_8b_f4<FMT>(ps[r], wa, wb, wc, wd);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < QUANT_M_TILE; ++i) {
                uint mr = min(m0 + i, M - 1);
                ulong ao = ulong(mr) * K + k_off;
                float d = dot(wa, quant_load_x_f4(A, ao))
                        + dot(wb, quant_load_x_f4(A, ao + 4))
                        + dot(wc, quant_load_x_f4(A, ao + 8))
                        + dot(wd, quant_load_x_f4(A, ao + 12));
                if constexpr (FMT == 3 || FMT == 9) acc[i][r] += d;
                else if constexpr (FMT == 2) acc[i][r] = fma(d, scs[r], fma(sx[i], bis[r], acc[i][r]));
                else acc[i][r] = fma(d, scs[r], acc[i][r]);
            }
        }
    }
}

template <int FMT>
inline void quant_simt_quads512_impl(device const uchar *A,
                                     device const uchar *W,
                                     device const uchar *S,
                                     device const uchar *B,
                                     device uchar *C,
                                     constant QuantMatParams &p,
                                     uint2 tgid, uint sgid, uint nsgs, uint lane) {
    uint row0 = (tgid.x * nsgs + sgid) * 4u;
    uint m0 = tgid.y * QUANT_M_TILE;
    if (quant_stopped(p) || row0 >= p.N) return;
    uint K = p.K;
    float acc[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < QUANT_M_TILE; ++i) {
        acc[i][0] = 0.0f; acc[i][1] = 0.0f; acc[i][2] = 0.0f; acc[i][3] = 0.0f;
    }

    if constexpr (FMT == 6 || FMT == 8 || FMT == 10 || FMT == 11) {
        ulong w8_stride = ulong(K) >> 4;
        auto w0 = reinterpret_cast<device const uint2 *>(W + ulong(row0) * (ulong(K) >> 1));
        auto w1 = w0 + w8_stride;
        auto w2 = w1 + w8_stride;
        auto w3 = w2 + w8_stride;
        ulong s_stride = quant_scale_row_stride_bytes<FMT>(K);
        device const uchar *s0 = S + ulong(row0) * s_stride;
        device const uchar *s1 = s0 + s_stride;
        device const uchar *s2 = s1 + s_stride;
        device const uchar *s3 = s2 + s_stride;

        uint col = 0u;
        for (; col + 512u <= K; col += 512u) {
            quant_q512_4b_step<FMT>(A, K, p.M, m0, col, lane, w0, w1, w2, w3, s0, s1, s2, s3, acc);
        }
        if (QUANT_K_TAIL256 && col + 256u <= K && lane < 16u) {
            quant_q512_4b_step<FMT>(A, K, p.M, m0, col, lane, w0, w1, w2, w3, s0, s1, s2, s3, acc);
        }
    } else if constexpr (FMT == 5) {
        ulong w8_stride = ulong(K) >> 4;
        ulong p_stride = ulong(K) >> 6;
        auto w0 = reinterpret_cast<device const uint2 *>(W + ulong(row0) * (ulong(K) >> 1));
        auto w1 = w0 + w8_stride;
        auto w2 = w1 + w8_stride;
        auto w3 = w2 + w8_stride;
        auto s0 = reinterpret_cast<device const bfloat *>(S) + ulong(row0) * p_stride;
        auto b0 = reinterpret_cast<device const bfloat *>(B) + ulong(row0) * p_stride;

        uint col = 0u;
        for (; col + 512u <= K; col += 512u) {
            quant_q512_i4g64_step(A, K, p.M, m0, col, lane, p_stride, w0, w1, w2, w3, s0, b0, acc);
        }
        if (QUANT_K_TAIL256 && col + 256u <= K && lane < 16u) {
            quant_q512_i4g64_step(A, K, p.M, m0, col, lane, p_stride, w0, w1, w2, w3, s0, b0, acc);
        }
    } else if constexpr (FMT == 2 || FMT == 3 || FMT == 4 || FMT == 7 || FMT == 9) {
        ulong w16_stride = ulong(K) >> 4;
        auto w0 = reinterpret_cast<device const uint4 *>(W + ulong(row0) * ulong(K));
        auto w1 = w0 + w16_stride;
        auto w2 = w1 + w16_stride;
        auto w3 = w2 + w16_stride;
        ulong s_stride = quant_scale_row_stride_bytes<FMT>(K);
        device const uchar *s0 = S + ulong(row0) * s_stride;
        device const uchar *s1 = s0 + s_stride;
        device const uchar *s2 = s1 + s_stride;
        device const uchar *s3 = s2 + s_stride;
        ulong p_stride = ulong(K) >> 6;
        auto sb0 = reinterpret_cast<device const bfloat *>(S) + ulong(row0) * p_stride;
        auto bb0 = reinterpret_cast<device const bfloat *>(B) + ulong(row0) * p_stride;

        uint col = 0u;
        for (; col + 512u <= K; col += 512u) {
            quant_q512_8b_step<FMT>(A, K, p.M, m0, col, lane, p_stride, w0, w1, w2, w3, s0, s1, s2, s3, sb0, bb0, acc);
        }
        if (QUANT_K_TAIL256 && col + 256u <= K && lane < 16u) {
            quant_q512_8b_step<FMT>(A, K, p.M, m0, col, lane, p_stride, w0, w1, w2, w3, s0, s1, s2, s3, sb0, bb0, acc);
        }
    } else {
        // 16-bit dense formats (FP16, BF16): 4 rows/SIMD, 16 elems/lane (32B/lane)!
        ulong w8_stride = ulong(K) >> 3; // uint4 per row (8 elems/uint4)
        auto w0 = reinterpret_cast<device const uint4 *>(W + ulong(row0) * ulong(K) * 2ul);
        auto w1 = w0 + w8_stride;
        auto w2 = w1 + w8_stride;
        auto w3 = w2 + w8_stride;
        uint col = 0u;
        for (; col + 512u <= K; col += 512u) {
            uint wi = (col >> 3) + lane * 2u;
            ulong k_off = ulong(col) + ulong(lane) * 16ul;
            uint4 p0a = w0[wi], p0b = w0[wi + 1u];
            uint4 p1a = w1[wi], p1b = w1[wi + 1u];
            uint4 p2a = w2[wi], p2b = w2[wi + 1u];
            uint4 p3a = w3[wi], p3b = w3[wi + 1u];
            uint4 pa[4] = {p0a, p1a, p2a, p3a};
            uint4 pb[4] = {p0b, p1b, p2b, p3b};
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4; ++r) {
                float4 wa, wb, wc, wd;
                if constexpr (FMT == 0) {
                    wa = float4(as_type<half4>(pa[r].xy));   wb = float4(as_type<half4>(pa[r].zw));
                    wc = float4(as_type<half4>(pb[r].xy));   wd = float4(as_type<half4>(pb[r].zw));
                } else {
                    wa = float4(as_type<bfloat4>(pa[r].xy)); wb = float4(as_type<bfloat4>(pa[r].zw));
                    wc = float4(as_type<bfloat4>(pb[r].xy)); wd = float4(as_type<bfloat4>(pb[r].zw));
                }
                #pragma clang loop unroll(full)
                for (uint i = 0; i < QUANT_M_TILE; ++i) {
                    uint mr = min(m0 + i, p.M - 1);
                    ulong ao = ulong(mr) * K + k_off;
                    acc[i][r] += dot(wa, quant_load_x_f4(A, ao))
                               + dot(wb, quant_load_x_f4(A, ao + 4))
                               + dot(wc, quant_load_x_f4(A, ao + 8))
                               + dot(wd, quant_load_x_f4(A, ao + 12));
                }
            }
        }
        if (col + 256u <= K) {
            uint wi = (col >> 3) + lane;
            ulong k_off = ulong(col) + ulong(lane) * 8ul;
            uint4 p0a = w0[wi], p1a = w1[wi], p2a = w2[wi], p3a = w3[wi];
            uint4 pa[4] = {p0a, p1a, p2a, p3a};
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4; ++r) {
                float4 wa, wb;
                if constexpr (FMT == 0) {
                    wa = float4(as_type<half4>(pa[r].xy));   wb = float4(as_type<half4>(pa[r].zw));
                } else {
                    wa = float4(as_type<bfloat4>(pa[r].xy)); wb = float4(as_type<bfloat4>(pa[r].zw));
                }
                #pragma clang loop unroll(full)
                for (uint i = 0; i < QUANT_M_TILE; ++i) {
                    uint mr = min(m0 + i, p.M - 1);
                    ulong ao = ulong(mr) * K + k_off;
                    acc[i][r] += dot(wa, quant_load_x_f4(A, ao))
                               + dot(wb, quant_load_x_f4(A, ao + 4));
                }
            }
        }
    }

    float post[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if constexpr (FMT == 3 || FMT == 9 || FMT == 11) {
        device const float *sf = reinterpret_cast<device const float *>(S);
        post[0] = sf[row0]; post[1] = sf[row0 + 1]; post[2] = sf[row0 + 2]; post[3] = sf[row0 + 3];
    } else if constexpr (FMT == 10) {
        post[0] = p.tensor_scale; post[1] = p.tensor_scale; post[2] = p.tensor_scale; post[3] = p.tensor_scale;
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < QUANT_M_TILE; ++i) {
        float y0 = quant_maybe_clamp(simd_sum(acc[i][0]) * post[0], p.clamp_scale);
        float y1 = quant_maybe_clamp(simd_sum(acc[i][1]) * post[1], p.clamp_scale);
        float y2 = quant_maybe_clamp(simd_sum(acc[i][2]) * post[2], p.clamp_scale);
        float y3 = quant_maybe_clamp(simd_sum(acc[i][3]) * post[3], p.clamp_scale);
        if (lane == 0 && m0 + i < p.M) {
            ulong base = ulong(m0 + i) * p.N + row0;
            quant_store_y(C, base + 0u, y0, p.out_f16);
            quant_store_y(C, base + 1u, y1, p.out_f16);
            quant_store_y(C, base + 2u, y2, p.out_f16);
            quant_store_y(C, base + 3u, y3, p.out_f16);
        }
    }
}

#define DEF_QUANT_SIMT_Q512_DENSE(NAME, FMT) \
kernel void NAME(device const uchar *A [[buffer(0)]], \
                 device const uchar *W [[buffer(1)]], \
                 device uchar *C [[buffer(2)]], \
                 constant QuantMatParams &p [[buffer(3)]], \
                 uint2 tgid [[threadgroup_position_in_grid]], \
                 uint sgid [[simdgroup_index_in_threadgroup]], \
                 uint nsgs [[simdgroups_per_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    quant_simt_quads512_impl<FMT>(A, W, W, W, C, p, tgid, sgid, nsgs, lane); \
}

#define DEF_QUANT_SIMT_Q512_SCALED(NAME, FMT) \
kernel void NAME(device const uchar *A [[buffer(0)]], \
                 device const uchar *W [[buffer(1)]], \
                 device const uchar *S [[buffer(2)]], \
                 device uchar *C [[buffer(3)]], \
                 constant QuantMatParams &p [[buffer(4)]], \
                 uint2 tgid [[threadgroup_position_in_grid]], \
                 uint sgid [[simdgroup_index_in_threadgroup]], \
                 uint nsgs [[simdgroups_per_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    quant_simt_quads512_impl<FMT>(A, W, S, S, C, p, tgid, sgid, nsgs, lane); \
}

#define DEF_QUANT_SIMT_Q512_AFFINE(NAME, FMT) \
kernel void NAME(device const uchar *A [[buffer(0)]], \
                 device const uchar *W [[buffer(1)]], \
                 device const uchar *S [[buffer(2)]], \
                 device const uchar *B [[buffer(3)]], \
                 device uchar *C [[buffer(4)]], \
                 constant QuantMatParams &p [[buffer(5)]], \
                 uint2 tgid [[threadgroup_position_in_grid]], \
                 uint sgid [[simdgroup_index_in_threadgroup]], \
                 uint nsgs [[simdgroups_per_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    quant_simt_quads512_impl<FMT>(A, W, S, B, C, p, tgid, sgid, nsgs, lane); \
}

DEF_QUANT_SIMT_Q512_DENSE (quant_simt_q512_fp16,     0)
DEF_QUANT_SIMT_Q512_DENSE (quant_simt_q512_bf16,     1)
DEF_QUANT_SIMT_Q512_AFFINE(quant_simt_q512_int8_g64, 2)
DEF_QUANT_SIMT_Q512_SCALED(quant_simt_q512_int8_row, 3)
DEF_QUANT_SIMT_Q512_SCALED(quant_simt_q512_mxint8,   4)
DEF_QUANT_SIMT_Q512_AFFINE(quant_simt_q512_int4_g64, 5)
DEF_QUANT_SIMT_Q512_SCALED(quant_simt_q512_mxint4,   6)
DEF_QUANT_SIMT_Q512_SCALED(quant_simt_q512_mxfp8,    7)
DEF_QUANT_SIMT_Q512_SCALED(quant_simt_q512_mxfp4,    8)
DEF_QUANT_SIMT_Q512_SCALED(quant_simt_q512_nvfp8,    9)
DEF_QUANT_SIMT_Q512_SCALED(quant_simt_q512_nvfp4,   10)
DEF_QUANT_SIMT_Q512_SCALED(quant_simt_q512_int4_row,11)

// ============================================================================
// 1c. PORTABLE METAL 3+ SIMDGROUP_MATRIX (8x8) TILED GEMM (BM=64/32, BN=64, BK=64)
//     - Runs on Apple M1-M4 (Metal 3) and whenever stop_addr != 0 (e.g. MoE miss
//       guard) or clamp_scale != 0; zero separate activation cast pass needed.
//     - 4-thread contiguous row loads (64 elems/row per K-tile) + 4x4 HMMA pipes
//       matching prefill.metal's 16 KiB SRAM tiling for full M1-M4 throughput.
// ============================================================================

template <int BM>
inline void quant_sgmm_load_a_bmx64(device const uchar *A, threadgroup half *A_tg,
                                    int m0, int m_len, int k, uint K, uint x_f16, uint tid) {
    uint r_base = tid >> 2;        // 0..31
    uint chunk  = tid & 3u;        // 0..3 (16 elems each = 4 x half4)
    uint col_off = uint(k) + chunk * 16u;
    constexpr uint PASSES = (BM <= 32) ? 1u : 2u;
    #pragma clang loop unroll(full)
    for (uint pass = 0u; pass < PASSES; ++pass) {
        uint r = r_base + pass * 32u;
        threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(A_tg + r * 64u + chunk * 16u);
        if (int(r) < m_len) {
            ulong elem_off = ulong(m0 + int(r)) * K + col_off;
            if (x_f16 != 0u) {
                auto src4 = reinterpret_cast<device const half4 *>(
                    reinterpret_cast<device const half *>(A) + elem_off);
                dst4[0] = src4[0]; dst4[1] = src4[1]; dst4[2] = src4[2]; dst4[3] = src4[3];
            } else {
                auto src4 = reinterpret_cast<device const float4 *>(
                    reinterpret_cast<device const float *>(A) + elem_off);
                dst4[0] = half4(clamp(src4[0], -65504.0f, 65504.0f));
                dst4[1] = half4(clamp(src4[1], -65504.0f, 65504.0f));
                dst4[2] = half4(clamp(src4[2], -65504.0f, 65504.0f));
                dst4[3] = half4(clamp(src4[3], -65504.0f, 65504.0f));
            }
        } else {
            dst4[0] = half4(0.0h); dst4[1] = half4(0.0h);
            dst4[2] = half4(0.0h); dst4[3] = half4(0.0h);
        }
    }
}

template <int FMT>
inline void quant_sgmm_load_b_64x64(device const uchar *W, device const uchar *S,
                                    device const uchar *B, threadgroup half *B_tg,
                                    int n0, uint N, int k, uint K, uint tid) {
    uint r_base = tid >> 2;        // 0..31
    uint chunk  = tid & 3u;        // 0..3 (16 elems each; 4 threads read 64 contiguous elems/row)
    uint wi16   = (uint(k) >> 4) + chunk;
    ulong w_stride = quant_row_stride_bytes<FMT>(K);
    ulong s_stride = quant_scale_row_stride_bytes<FMT>(K);
    #pragma clang loop unroll(full)
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint r = r_base + pass * 32u;
        uint row = uint(n0) + r;
        threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(B_tg + r * 64u + chunk * 16u);
        if (row >= N) {
            dst4[0] = half4(0.0h); dst4[1] = half4(0.0h);
            dst4[2] = half4(0.0h); dst4[3] = half4(0.0h);
            continue;
        }
        device const uchar *w_row = W + ulong(row) * w_stride;
        device const uchar *s_row = S + ulong(row) * s_stride;
        device const uchar *b_row = B + ulong(row) * s_stride;

        if constexpr (FMT == 0) {
            auto src4 = reinterpret_cast<device const half4 *>(w_row) + (ulong(wi16) << 2);
            dst4[0] = src4[0]; dst4[1] = src4[1]; dst4[2] = src4[2]; dst4[3] = src4[3];
        } else if constexpr (FMT == 1) {
            auto src = reinterpret_cast<device const uint2 *>(w_row) + (ulong(wi16) << 2);
            dst4[0] = half4(float4(as_type<bfloat4>(src[0])));
            dst4[1] = half4(float4(as_type<bfloat4>(src[1])));
            dst4[2] = half4(float4(as_type<bfloat4>(src[2])));
            dst4[3] = half4(float4(as_type<bfloat4>(src[3])));
        } else if constexpr (FMT == 8 || FMT == 10 || FMT == 6 || FMT == 11) {
            uint2 pk = reinterpret_cast<device const uint2 *>(w_row)[wi16];
            half4 w0, w1, w2, w3;
            quant_q512_unpack16_h4<FMT>(pk, w0, w1, w2, w3);
            if constexpr (FMT == 11) {
                dst4[0] = w0; dst4[1] = w1; dst4[2] = w2; dst4[3] = w3;
            } else {
                half sc = (FMT == 10) ? kQuantFp8E4M3[s_row[wi16]]
                                      : half(quant_ue8m0_to_float(s_row[(uint(k) >> 5) + (chunk >> 1)]));
                dst4[0] = w0 * sc; dst4[1] = w1 * sc; dst4[2] = w2 * sc; dst4[3] = w3 * sc;
            }
        } else if constexpr (FMT == 5) {
            uint2 pk = reinterpret_cast<device const uint2 *>(w_row)[wi16];
            uint gi = uint(k) >> 6;
            half sc = half(float(reinterpret_cast<device const bfloat *>(s_row)[gi]));
            half bi = half(float(reinterpret_cast<device const bfloat *>(b_row)[gi]));
            half4 w0, w1, w2, w3;
            quant_q512_unpack16_h4<5>(pk, w0, w1, w2, w3);
            dst4[0] = fma(w0, sc, bi); dst4[1] = fma(w1, sc, bi);
            dst4[2] = fma(w2, sc, bi); dst4[3] = fma(w3, sc, bi);
        } else {
            uint4 pk = reinterpret_cast<device const uint4 *>(w_row)[wi16];
            float4 w0, w1, w2, w3;
            quant_q512_unpack16_8b_f4<FMT>(pk, w0, w1, w2, w3);
            if constexpr (FMT == 3 || FMT == 9) {
                dst4[0] = half4(w0); dst4[1] = half4(w1); dst4[2] = half4(w2); dst4[3] = half4(w3);
            } else if constexpr (FMT == 2) {
                uint gi = uint(k) >> 6;
                float sc = float(reinterpret_cast<device const bfloat *>(s_row)[gi]);
                float bi = float(reinterpret_cast<device const bfloat *>(b_row)[gi]);
                dst4[0] = half4(fma(w0, sc, bi)); dst4[1] = half4(fma(w1, sc, bi));
                dst4[2] = half4(fma(w2, sc, bi)); dst4[3] = half4(fma(w3, sc, bi));
            } else {
                float sc = quant_ue8m0_to_float(s_row[(uint(k) >> 5) + (chunk >> 1)]);
                dst4[0] = half4(w0 * sc); dst4[1] = half4(w1 * sc);
                dst4[2] = half4(w2 * sc); dst4[3] = half4(w3 * sc);
            }
        }
    }
}

template <int FMT, int BM>
inline void quant_sgmm_bmx64_impl(device const uchar *A,
                                  device const uchar *W,
                                  device const uchar *S,
                                  device const uchar *B,
                                  device uchar *C,
                                  constant QuantMatParams &p,
                                  threadgroup float4 *smem,
                                  uint2 tgid, uint tid, uint sg) {
    int n0 = int(tgid.x) * 64, m0 = int(tgid.y) * BM;
    int n_rem = min(64, int(p.N) - n0), m_len = min(BM, int(p.M) - m0);
    if (quant_stopped(p) || n_rem <= 0 || m_len <= 0) return;

    threadgroup half *A_tg = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *B_tg = A_tg + uint(BM) * 64u;

    constexpr uint IM = uint(BM) / 16u;
    simdgroup_float8x8 acc[IM][4];
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < IM; ++im) {
        #pragma clang loop unroll(full)
        for (uint in = 0u; in < 4u; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint sg_m = (sg >> 1) * (uint(BM) / 2u);
    uint sg_n = (sg & 1u) * 32u;
    for (int k = 0; k < int(p.K); k += 64) {
        quant_sgmm_load_a_bmx64<BM>(A, A_tg, m0, m_len, k, p.K, p.x_f16, tid);
        quant_sgmm_load_b_64x64<FMT>(W, S, B, B_tg, n0, p.N, k, p.K, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a[IM], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < IM; ++im) {
                simdgroup_load(a[im], A_tg + (sg_m + im * 8u) * 64u + kk, 64u);
            }
            #pragma clang loop unroll(full)
            for (uint in = 0u; in < 4u; ++in) {
                simdgroup_load(b[in], B_tg + (sg_n + in * 8u) * 64u + kk, 64u, ulong2(0, 0), true);
            }
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < IM; ++im) {
                #pragma clang loop unroll(full)
                for (uint in = 0u; in < 4u; ++in) {
                    simdgroup_multiply_accumulate(acc[im][in], a[im], b[in], acc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *C_tg = reinterpret_cast<threadgroup float *>(smem);
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < IM; ++im) {
        #pragma clang loop unroll(full)
        for (uint in = 0u; in < 4u; ++in) {
            simdgroup_store(acc[im][in], C_tg + (sg_m + im * 8u) * 64u + (sg_n + in * 8u), 64u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = uint(m_len) * 64u;
    for (uint idx = tid; idx < total; idx += 128u) {
        uint r = idx >> 6;
        uint c = idx & 63u;
        if (int(c) < n_rem) {
            float v = C_tg[idx];
            if constexpr (FMT == 3 || FMT == 9 || FMT == 11) {
                v *= reinterpret_cast<device const float *>(S)[uint(n0) + c];
            } else if constexpr (FMT == 10) {
                v *= p.tensor_scale;
            }
            v = quant_maybe_clamp(v, p.clamp_scale);
            quant_store_y(C, ulong(m0 + int(r)) * p.N + uint(n0) + c, v, p.out_f16);
        }
    }
}

#define DEF_QUANT_SGMM_DENSE(NAME, FMT, BM, SMEM4) \
kernel void NAME(device const uchar *A [[buffer(0)]], \
                 device const uchar *W [[buffer(1)]], \
                 device uchar *C [[buffer(2)]], \
                 constant QuantMatParams &p [[buffer(3)]], \
                 uint2 tgid [[threadgroup_position_in_grid]], \
                 uint tid [[thread_index_in_threadgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float4 smem[SMEM4]; \
    quant_sgmm_bmx64_impl<FMT, BM>(A, W, W, W, C, p, smem, tgid, tid, sg); \
}

#define DEF_QUANT_SGMM_SCALED(NAME, FMT, BM, SMEM4) \
kernel void NAME(device const uchar *A [[buffer(0)]], \
                 device const uchar *W [[buffer(1)]], \
                 device const uchar *S [[buffer(2)]], \
                 device uchar *C [[buffer(3)]], \
                 constant QuantMatParams &p [[buffer(4)]], \
                 uint2 tgid [[threadgroup_position_in_grid]], \
                 uint tid [[thread_index_in_threadgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float4 smem[SMEM4]; \
    quant_sgmm_bmx64_impl<FMT, BM>(A, W, S, S, C, p, smem, tgid, tid, sg); \
}

#define DEF_QUANT_SGMM_AFFINE(NAME, FMT, BM, SMEM4) \
kernel void NAME(device const uchar *A [[buffer(0)]], \
                 device const uchar *W [[buffer(1)]], \
                 device const uchar *S [[buffer(2)]], \
                 device const uchar *B [[buffer(3)]], \
                 device uchar *C [[buffer(4)]], \
                 constant QuantMatParams &p [[buffer(5)]], \
                 uint2 tgid [[threadgroup_position_in_grid]], \
                 uint tid [[thread_index_in_threadgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float4 smem[SMEM4]; \
    quant_sgmm_bmx64_impl<FMT, BM>(A, W, S, B, C, p, smem, tgid, tid, sg); \
}

DEF_QUANT_SGMM_DENSE (quant_sgmm_32x64_fp16,     0, 32, 768)
DEF_QUANT_SGMM_DENSE (quant_sgmm_32x64_bf16,     1, 32, 768)
DEF_QUANT_SGMM_AFFINE(quant_sgmm_32x64_int8_g64, 2, 32, 768)
DEF_QUANT_SGMM_SCALED(quant_sgmm_32x64_int8_row, 3, 32, 768)
DEF_QUANT_SGMM_SCALED(quant_sgmm_32x64_mxint8,   4, 32, 768)
DEF_QUANT_SGMM_AFFINE(quant_sgmm_32x64_int4_g64, 5, 32, 768)
DEF_QUANT_SGMM_SCALED(quant_sgmm_32x64_mxint4,   6, 32, 768)
DEF_QUANT_SGMM_SCALED(quant_sgmm_32x64_mxfp8,    7, 32, 768)
DEF_QUANT_SGMM_SCALED(quant_sgmm_32x64_mxfp4,    8, 32, 768)
DEF_QUANT_SGMM_SCALED(quant_sgmm_32x64_nvfp8,    9, 32, 768)
DEF_QUANT_SGMM_SCALED(quant_sgmm_32x64_nvfp4,   10, 32, 768)
DEF_QUANT_SGMM_SCALED(quant_sgmm_32x64_int4_row,11, 32, 768)

DEF_QUANT_SGMM_DENSE (quant_sgmm_64x64_fp16,     0, 64, 1024)
DEF_QUANT_SGMM_DENSE (quant_sgmm_64x64_bf16,     1, 64, 1024)
DEF_QUANT_SGMM_AFFINE(quant_sgmm_64x64_int8_g64, 2, 64, 1024)
DEF_QUANT_SGMM_SCALED(quant_sgmm_64x64_int8_row, 3, 64, 1024)
DEF_QUANT_SGMM_SCALED(quant_sgmm_64x64_mxint8,   4, 64, 1024)
DEF_QUANT_SGMM_AFFINE(quant_sgmm_64x64_int4_g64, 5, 64, 1024)
DEF_QUANT_SGMM_SCALED(quant_sgmm_64x64_mxint4,   6, 64, 1024)
DEF_QUANT_SGMM_SCALED(quant_sgmm_64x64_mxfp8,    7, 64, 1024)
DEF_QUANT_SGMM_SCALED(quant_sgmm_64x64_mxfp4,    8, 64, 1024)
DEF_QUANT_SGMM_SCALED(quant_sgmm_64x64_nvfp8,    9, 64, 1024)
DEF_QUANT_SGMM_SCALED(quant_sgmm_64x64_nvfp4,   10, 64, 1024)
DEF_QUANT_SGMM_SCALED(quant_sgmm_64x64_int4_row,11, 64, 1024)

#define DEF_QUANT_SIMT_DENSE(NAME, FMT) \
kernel void NAME(device const uchar *A [[buffer(0)]], \
                 device const uchar *W [[buffer(1)]], \
                 device uchar *C [[buffer(2)]], \
                 constant QuantMatParams &p [[buffer(3)]], \
                 uint2 tgid [[threadgroup_position_in_grid]], \
                 uint sgid [[simdgroup_index_in_threadgroup]], \
                 uint nsgs [[simdgroups_per_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    quant_simt_pair_impl<FMT>(A, W, W, W, C, p, tgid, sgid, nsgs, lane); \
}

#define DEF_QUANT_SIMT_SCALED(NAME, FMT) \
kernel void NAME(device const uchar *A [[buffer(0)]], \
                 device const uchar *W [[buffer(1)]], \
                 device const uchar *S [[buffer(2)]], \
                 device uchar *C [[buffer(3)]], \
                 constant QuantMatParams &p [[buffer(4)]], \
                 uint2 tgid [[threadgroup_position_in_grid]], \
                 uint sgid [[simdgroup_index_in_threadgroup]], \
                 uint nsgs [[simdgroups_per_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    quant_simt_pair_impl<FMT>(A, W, S, S, C, p, tgid, sgid, nsgs, lane); \
}

#define DEF_QUANT_SIMT_AFFINE(NAME, FMT) \
kernel void NAME(device const uchar *A [[buffer(0)]], \
                 device const uchar *W [[buffer(1)]], \
                 device const uchar *S [[buffer(2)]], \
                 device const uchar *B [[buffer(3)]], \
                 device uchar *C [[buffer(4)]], \
                 constant QuantMatParams &p [[buffer(5)]], \
                 uint2 tgid [[threadgroup_position_in_grid]], \
                 uint sgid [[simdgroup_index_in_threadgroup]], \
                 uint nsgs [[simdgroups_per_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    quant_simt_pair_impl<FMT>(A, W, S, B, C, p, tgid, sgid, nsgs, lane); \
}

DEF_QUANT_SIMT_DENSE (quant_simt_fp16,     0)
DEF_QUANT_SIMT_DENSE (quant_simt_bf16,     1)
DEF_QUANT_SIMT_AFFINE(quant_simt_int8_g64, 2)
DEF_QUANT_SIMT_SCALED(quant_simt_int8_row, 3)
DEF_QUANT_SIMT_SCALED(quant_simt_mxint8,   4)
DEF_QUANT_SIMT_AFFINE(quant_simt_int4_g64, 5)
DEF_QUANT_SIMT_SCALED(quant_simt_mxint4,   6)
DEF_QUANT_SIMT_SCALED(quant_simt_mxfp8,    7)
DEF_QUANT_SIMT_SCALED(quant_simt_mxfp4,    8)
DEF_QUANT_SIMT_SCALED(quant_simt_nvfp8,    9)
DEF_QUANT_SIMT_SCALED(quant_simt_nvfp4,   10)
DEF_QUANT_SIMT_SCALED(quant_simt_int4_row,11)

// 4-SIMD-per-row (128 threads) parallel K-reduction SIMT primitive for narrow
// matrices (rows <= 512, K % 1024 == 0, M = 1..8): 4x more active SIMDs than
// quant_simt_* with ZERO Split-K partial writes and ZERO inter-kernel barriers.
template <int FMT>
inline void quant_simt_k4_impl(device const uchar *A,
                               device const uchar *W,
                               device const uchar *S,
                               device const uchar *B,
                               device uchar *C,
                               constant QuantMatParams &p,
                               uint2 tgid, uint sgid, uint lane,
                               threadgroup float (*part)[8]) {
    uint row = tgid.x;
    uint m0 = tgid.y * QUANT_M_TILE;
    if (quant_stopped(p) || row >= p.N) return;
    uint K = p.K;
    uint groups8 = K >> 3;
    uint chunk = groups8 >> 2;
    uint start = sgid * chunk;
    uint end = start + chunk;
    ulong w_stride = quant_row_stride_bytes<FMT>(K);
    ulong s_stride = quant_scale_row_stride_bytes<FMT>(K);
    device const uchar *w0 = W + ulong(row) * w_stride;
    device const uchar *s0 = S + ulong(row) * s_stride;
    device const uchar *b0 = B + ulong(row) * s_stride;

    float acc[8];
    for (uint r = 0; r < QUANT_M_TILE; ++r) acc[r] = 0.0f;

    uint g = start + lane;
    for (; g + 32 < end; g += 64) {
        uint4 ra = quant_fetch8<FMT>(w0, g);
        uint4 rb = quant_fetch8<FMT>(w0, g + 32);
        float4 w_lo, w_hi;
        quant_unpack8_f32<FMT>(ra, s0, b0, g, w_lo, w_hi);
        #pragma clang loop unroll(full)
        for (uint r = 0; r < QUANT_M_TILE; ++r) {
            uint mr = min(m0 + r, p.M - 1);
            ulong ao = ulong(mr) * K + (ulong(g) << 3);
            acc[r] += dot(w_lo, quant_load_x_f4(A, ao)) + dot(w_hi, quant_load_x_f4(A, ao + 4));
        }
        quant_unpack8_f32<FMT>(rb, s0, b0, g + 32, w_lo, w_hi);
        #pragma clang loop unroll(full)
        for (uint r = 0; r < QUANT_M_TILE; ++r) {
            uint mr = min(m0 + r, p.M - 1);
            ulong ao = ulong(mr) * K + (ulong(g + 32) << 3);
            acc[r] += dot(w_lo, quant_load_x_f4(A, ao)) + dot(w_hi, quant_load_x_f4(A, ao + 4));
        }
    }
    for (; g < end; g += 32) {
        uint4 ra = quant_fetch8<FMT>(w0, g);
        float4 w_lo, w_hi;
        quant_unpack8_f32<FMT>(ra, s0, b0, g, w_lo, w_hi);
        #pragma clang loop unroll(full)
        for (uint r = 0; r < QUANT_M_TILE; ++r) {
            uint mr = min(m0 + r, p.M - 1);
            ulong ao = ulong(mr) * K + (ulong(g) << 3);
            acc[r] += dot(w_lo, quant_load_x_f4(A, ao)) + dot(w_hi, quant_load_x_f4(A, ao + 4));
        }
    }
    for (uint r = 0; r < QUANT_M_TILE; ++r) {
        float v = simd_sum(acc[r]);
        if (lane == 0) part[sgid][r] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0 && lane < QUANT_M_TILE && m0 + lane < p.M) {
        float tot = (part[0][lane] + part[1][lane]) + (part[2][lane] + part[3][lane]);
        if constexpr (FMT == 3 || FMT == 9 || FMT == 11) {
            tot *= reinterpret_cast<device const float *>(S)[row];
        } else if constexpr (FMT == 10) {
            tot *= p.tensor_scale;
        }
        quant_store_y(C, ulong(m0 + lane) * p.N + row, quant_maybe_clamp(tot, p.clamp_scale), p.out_f16);
    }
}

#define DEF_QUANT_SIMT_K4_DENSE(NAME, FMT) \
kernel void NAME(device const uchar *A [[buffer(0)]], \
                 device const uchar *W [[buffer(1)]], \
                 device uchar *C [[buffer(2)]], \
                 constant QuantMatParams &p [[buffer(3)]], \
                 uint2 tgid [[threadgroup_position_in_grid]], \
                 uint sgid [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float part[4][8]; \
    quant_simt_k4_impl<FMT>(A, W, W, W, C, p, tgid, sgid, lane, part); \
}

#define DEF_QUANT_SIMT_K4_SCALED(NAME, FMT) \
kernel void NAME(device const uchar *A [[buffer(0)]], \
                 device const uchar *W [[buffer(1)]], \
                 device const uchar *S [[buffer(2)]], \
                 device uchar *C [[buffer(3)]], \
                 constant QuantMatParams &p [[buffer(4)]], \
                 uint2 tgid [[threadgroup_position_in_grid]], \
                 uint sgid [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float part[4][8]; \
    quant_simt_k4_impl<FMT>(A, W, S, S, C, p, tgid, sgid, lane, part); \
}

#define DEF_QUANT_SIMT_K4_AFFINE(NAME, FMT) \
kernel void NAME(device const uchar *A [[buffer(0)]], \
                 device const uchar *W [[buffer(1)]], \
                 device const uchar *S [[buffer(2)]], \
                 device const uchar *B [[buffer(3)]], \
                 device uchar *C [[buffer(4)]], \
                 constant QuantMatParams &p [[buffer(5)]], \
                 uint2 tgid [[threadgroup_position_in_grid]], \
                 uint sgid [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float part[4][8]; \
    quant_simt_k4_impl<FMT>(A, W, S, B, C, p, tgid, sgid, lane, part); \
}

DEF_QUANT_SIMT_K4_DENSE (quant_simt_k4_fp16,     0)
DEF_QUANT_SIMT_K4_DENSE (quant_simt_k4_bf16,     1)
DEF_QUANT_SIMT_K4_AFFINE(quant_simt_k4_int8_g64, 2)
DEF_QUANT_SIMT_K4_SCALED(quant_simt_k4_int8_row, 3)
DEF_QUANT_SIMT_K4_SCALED(quant_simt_k4_mxint8,   4)
DEF_QUANT_SIMT_K4_AFFINE(quant_simt_k4_int4_g64, 5)
DEF_QUANT_SIMT_K4_SCALED(quant_simt_k4_mxint4,   6)
DEF_QUANT_SIMT_K4_SCALED(quant_simt_k4_mxfp8,    7)
DEF_QUANT_SIMT_K4_SCALED(quant_simt_k4_mxfp4,    8)
DEF_QUANT_SIMT_K4_SCALED(quant_simt_k4_nvfp8,    9)
DEF_QUANT_SIMT_K4_SCALED(quant_simt_k4_nvfp4,   10)
DEF_QUANT_SIMT_K4_SCALED(quant_simt_k4_int4_row,11)

// Model-agnostic fused multi-projection SIMT primitive (up to 12 targets sharing X,
// e.g. Q+K+V or 5-layer context K+V in ONE GPU dispatch with zero Split-K barriers).
struct QuantMultiTarget {
    uint w_off;
    uint sc_off;
    uint bi_off;
    uint out_off;
    uint rows;
    uint row_prefix;
    float tensor_scale;
};

struct QuantMultiShape {
    uint M;
    uint K;
    uint count;
    uint total_rows;
    uint out_f16;
    QuantMultiTarget targets[12];
};

template <int FMT>
inline void quant_simt_multi_impl(device const uchar *A,
                                  device const uchar *W,
                                  device uchar *C,
                                  constant QuantMultiShape &p,
                                  uint2 tgid, uint sgid, uint nsgs, uint lane) {
    uint row = (tgid.x * nsgs + sgid) * 2;
    uint m0 = tgid.y * QUANT_M_TILE;
    if (row >= p.total_rows) return;
    uint t = 0;
    for (uint i = 1; i < p.count; ++i) {
        if (row >= p.targets[i].row_prefix) t = i;
    }
    QuantMultiTarget tgt = p.targets[t];
    uint local_row = row - tgt.row_prefix;
    uint K = p.K;
    uint groups8 = K >> 3;
    ulong w_stride = quant_row_stride_bytes<FMT>(K);
    ulong s_stride = quant_scale_row_stride_bytes<FMT>(K);
    device const uchar *w_base = W + tgt.w_off;
    device const uchar *s_base = W + tgt.sc_off;
    device const uchar *b_base = W + tgt.bi_off;
    device const uchar *w0 = w_base + ulong(local_row) * w_stride;
    device const uchar *w1 = w0 + w_stride;
    device const uchar *s0 = s_base + ulong(local_row) * s_stride;
    device const uchar *s1 = s0 + s_stride;
    device const uchar *b0 = b_base + ulong(local_row) * s_stride;
    device const uchar *b1 = b0 + s_stride;

    float acc0[8], acc1[8];
    for (uint r = 0; r < QUANT_M_TILE; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

    uint g = lane;
    for (; g + 32 < groups8; g += 64) {
        uint4 r0_a = quant_fetch8<FMT>(w0, g);
        uint4 r1_a = quant_fetch8<FMT>(w1, g);
        uint4 r0_b = quant_fetch8<FMT>(w0, g + 32);
        uint4 r1_b = quant_fetch8<FMT>(w1, g + 32);
        quant_step_pair<FMT>(A, K, p.M, m0, r0_a, r1_a, s0, b0, s1, b1, g, acc0, acc1);
        quant_step_pair<FMT>(A, K, p.M, m0, r0_b, r1_b, s0, b0, s1, b1, g + 32, acc0, acc1);
    }
    for (; g < groups8; g += 32) {
        uint4 r0 = quant_fetch8<FMT>(w0, g);
        uint4 r1 = quant_fetch8<FMT>(w1, g);
        quant_step_pair<FMT>(A, K, p.M, m0, r0, r1, s0, b0, s1, b1, g, acc0, acc1);
    }

    float post0 = 1.0f, post1 = 1.0f;
    if constexpr (FMT == 3 || FMT == 9 || FMT == 11) {
        device const float *sf = reinterpret_cast<device const float *>(s_base);
        post0 = sf[local_row];
        post1 = sf[local_row + 1];
    } else if constexpr (FMT == 10) {
        post0 = tgt.tensor_scale;
        post1 = tgt.tensor_scale;
    }
    device uchar *ct = C + tgt.out_off;
    for (uint r = 0; r < QUANT_M_TILE; ++r) {
        float y0 = simd_sum(acc0[r]) * post0;
        float y1 = simd_sum(acc1[r]) * post1;
        if (lane == 0 && m0 + r < p.M) {
            quant_store_y(ct, ulong(m0 + r) * tgt.rows + local_row, y0, p.out_f16);
            quant_store_y(ct, ulong(m0 + r) * tgt.rows + local_row + 1, y1, p.out_f16);
        }
    }
}

#define DEF_QUANT_SIMT_MULTI(NAME, FMT) \
kernel void NAME(device const uchar *A [[buffer(0)]], \
                 device const uchar *W [[buffer(1)]], \
                 device uchar *C [[buffer(2)]], \
                 constant QuantMultiShape &p [[buffer(3)]], \
                 uint2 tgid [[threadgroup_position_in_grid]], \
                 uint sgid [[simdgroup_index_in_threadgroup]], \
                 uint nsgs [[simdgroups_per_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    quant_simt_multi_impl<FMT>(A, W, C, p, tgid, sgid, nsgs, lane); \
}

DEF_QUANT_SIMT_MULTI(quant_simt_multi_fp16,     0)
DEF_QUANT_SIMT_MULTI(quant_simt_multi_bf16,     1)
DEF_QUANT_SIMT_MULTI(quant_simt_multi_int8_g64, 2)
DEF_QUANT_SIMT_MULTI(quant_simt_multi_int8_row, 3)
DEF_QUANT_SIMT_MULTI(quant_simt_multi_mxint8,   4)
DEF_QUANT_SIMT_MULTI(quant_simt_multi_int4_g64, 5)
DEF_QUANT_SIMT_MULTI(quant_simt_multi_mxint4,   6)
DEF_QUANT_SIMT_MULTI(quant_simt_multi_mxfp8,    7)
DEF_QUANT_SIMT_MULTI(quant_simt_multi_mxfp4,    8)
DEF_QUANT_SIMT_MULTI(quant_simt_multi_nvfp8,    9)
DEF_QUANT_SIMT_MULTI(quant_simt_multi_nvfp4,   10)
DEF_QUANT_SIMT_MULTI(quant_simt_multi_int4_row,11)

// ============================================================================
// 2. FUSED SwiGLU SIMT KERNELS (M = 1..3 fallback & NVFP4; M >= 4 uses NAX!)
// ============================================================================

template <int FMT>
inline void quant_swiglu_simt_impl(device const uchar *A,
                                   device const uchar *WG, device const uchar *SG,
                                   device const uchar *WU, device const uchar *SU,
                                   device uchar *Y, constant QuantMatParams &p,
                                   uint2 tgid, uint sgid, uint nsgs, uint lane) {
    uint row = tgid.x * nsgs + sgid;
    uint m0 = tgid.y * QUANT_M_TILE;
    if (row >= p.N) return;
    uint K = p.K;
    uint groups8 = K >> 3;
    ulong w_stride = quant_row_stride_bytes<FMT>(K);
    ulong s_stride = quant_scale_row_stride_bytes<FMT>(K);
    device const uchar *wg = WG + ulong(row) * w_stride;
    device const uchar *wu = WU + ulong(row) * w_stride;
    device const uchar *sg = SG + ulong(row) * s_stride;
    device const uchar *su = SU + ulong(row) * s_stride;

    float g_acc[8], u_acc[8];
    for (uint r = 0; r < QUANT_M_TILE; ++r) { g_acc[r] = 0.0f; u_acc[r] = 0.0f; }

    uint g = lane;
    for (; g + 32 < groups8; g += 64) {
        uint4 rg_a = quant_fetch8<FMT>(wg, g);
        uint4 ru_a = quant_fetch8<FMT>(wu, g);
        uint4 rg_b = quant_fetch8<FMT>(wg, g + 32);
        uint4 ru_b = quant_fetch8<FMT>(wu, g + 32);
        quant_step_pair<FMT>(A, K, p.M, m0, rg_a, ru_a, sg, sg, su, su, g, g_acc, u_acc);
        quant_step_pair<FMT>(A, K, p.M, m0, rg_b, ru_b, sg, sg, su, su, g + 32, g_acc, u_acc);
    }
    for (; g < groups8; g += 32) {
        uint4 rg = quant_fetch8<FMT>(wg, g);
        uint4 ru = quant_fetch8<FMT>(wu, g);
        quant_step_pair<FMT>(A, K, p.M, m0, rg, ru, sg, sg, su, su, g, g_acc, u_acc);
    }

    float g_post = 1.0f, u_post = 1.0f;
    if constexpr (FMT == 3 || FMT == 9 || FMT == 11) {
        g_post = reinterpret_cast<device const float *>(SG)[row];
        u_post = reinterpret_cast<device const float *>(SU)[row];
    } else if constexpr (FMT == 10) {
        g_post = p.tensor_scale;
        u_post = p.tensor_scale_b;
    }
    for (uint r = 0; r < QUANT_M_TILE; ++r) {
        float gv = simd_sum(g_acc[r]) * g_post;
        float uv = simd_sum(u_acc[r]) * u_post;
        if (lane == 0 && m0 + r < p.M) {
            quant_store_y(Y, ulong(m0 + r) * p.N + row, quant_silu(gv) * uv, p.out_f16);
        }
    }
}

#define DEF_QUANT_SWIGLU(NAME, FMT) \
kernel void NAME(device const uchar *A [[buffer(0)]], \
                 device const uchar *WG [[buffer(1)]], device const uchar *SG [[buffer(2)]], \
                 device const uchar *WU [[buffer(3)]], device const uchar *SU [[buffer(4)]], \
                 device uchar *Y [[buffer(5)]], constant QuantMatParams &p [[buffer(6)]], \
                 uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
                 uint nsgs [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    quant_swiglu_simt_impl<FMT>(A, WG, SG, WU, SU, Y, p, tgid, sgid, nsgs, lane); \
}

DEF_QUANT_SWIGLU(quant_swiglu_fp16,     0)
DEF_QUANT_SWIGLU(quant_swiglu_bf16,     1)
DEF_QUANT_SWIGLU(quant_swiglu_int8_row, 3)
DEF_QUANT_SWIGLU(quant_swiglu_mxint8,   4)
DEF_QUANT_SWIGLU(quant_swiglu_mxint4,   6)
DEF_QUANT_SWIGLU(quant_swiglu_mxfp8,    7)
DEF_QUANT_SWIGLU(quant_swiglu_mxfp4,    8)
DEF_QUANT_SWIGLU(quant_swiglu_nvfp8,    9)
DEF_QUANT_SWIGLU(quant_swiglu_nvfp4,   10)
DEF_QUANT_SWIGLU(quant_swiglu_int4_row,11)

// ============================================================================
// 3. ACTIVATION CAST, QUANTIZATION & SPLIT-K REDUCTION HELPERS
// ============================================================================

kernel void quant_cast_f32_to_f16(device const float *src [[buffer(0)]],
                                  device half *dst [[buffer(1)]],
                                  constant uint &count [[buffer(2)]],
                                  uint gid [[thread_position_in_grid]]) {
    if (gid < count) dst[gid] = half(clamp(src[gid], -65504.0f, 65504.0f));
}

kernel void quant_cast_f32_to_bf16(device const float *src [[buffer(0)]],
                                   device bfloat *dst [[buffer(1)]],
                                   constant uint &count [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
    if (gid < count) dst[gid] = bfloat(src[gid]);
}

kernel void quant_cast_f16_to_bf16(device const half *src [[buffer(0)]],
                                   device bfloat *dst [[buffer(1)]],
                                   constant uint &count [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
    if (gid < count) dst[gid] = bfloat(src[gid]);
}

kernel void quant_reduce_splitk(device const float *Part [[buffer(0)]],
                                device uchar *C [[buffer(1)]],
                                constant QuantMatParams &p [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
    uint total = p.M * p.N;
    if (gid >= total) return;
    float s = 0.0f;
    for (uint sp = 0; sp < p.splits; ++sp) s += Part[ulong(sp) * total + gid];
    quant_store_y(C, gid, s * p.tensor_scale, p.out_f16);
}

kernel void quant_reduce_splitk_row(device const float *Part [[buffer(0)]],
                                    device const float *S [[buffer(1)]],
                                    device uchar *C [[buffer(2)]],
                                    constant QuantMatParams &p [[buffer(3)]],
                                    uint gid [[thread_position_in_grid]]) {
    uint total = p.M * p.N;
    if (gid >= total) return;
    float s = 0.0f;
    for (uint sp = 0; sp < p.splits; ++sp) s += Part[ulong(sp) * total + gid];
    quant_store_y(C, gid, s * S[gid % p.N], p.out_f16);
}

kernel void quant_reduce_swiglu(device const float *Part [[buffer(0)]],
                                device uchar *Y [[buffer(1)]],
                                constant QuantMatParams &p [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
    uint total = p.M * p.N;
    if (gid >= total) return;
    float g = 0.0f, u = 0.0f;
    for (uint sp = 0; sp < p.splits; ++sp) {
        g += Part[ulong(sp) * total + gid];
        u += Part[ulong(sp + p.splits) * total + gid];
    }
    quant_store_y(Y, gid, quant_silu(g) * u, p.out_f16);
}

kernel void quant_reduce_swiglu_row(device const float *Part [[buffer(0)]],
                                    device const float *SG [[buffer(1)]],
                                    device const float *SU [[buffer(2)]],
                                    device uchar *Y [[buffer(3)]],
                                    constant QuantMatParams &p [[buffer(4)]],
                                    uint gid [[thread_position_in_grid]]) {
    uint total = p.M * p.N;
    if (gid >= total) return;
    float g = 0.0f, u = 0.0f;
    for (uint sp = 0; sp < p.splits; ++sp) {
        g += Part[ulong(sp) * total + gid];
        u += Part[ulong(sp + p.splits) * total + gid];
    }
    uint col = gid % p.N;
    quant_store_y(Y, gid, quant_silu(g * SG[col]) * (u * SU[col]), p.out_f16);
}

kernel void quant_act_int8_row(device const uchar *A [[buffer(0)]],
                               device char *AQ [[buffer(1)]],
                               device float *AS [[buffer(2)]],
                               constant QuantMatParams &p [[buffer(3)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    if (row >= p.M) return;
    uint K = p.K;
    float amax = 0.0f;
    for (uint k = lane * 8; k < K; k += 256) {
        ulong ao = ulong(row) * K + k;
        float4 a = quant_load_x_f4_dyn(A, ao, p.x_f16);
        float4 b = quant_load_x_f4_dyn(A, ao + 4, p.x_f16);
        amax = max(amax, max(max(abs(a.x), abs(a.y)), max(abs(a.z), abs(a.w))));
        amax = max(amax, max(max(abs(b.x), abs(b.y)), max(abs(b.z), abs(b.w))));
    }
    amax = simd_max(amax);
    float sc = amax > 0.0f ? (amax / 127.0f) : 1.0f;
    if (lane == 0) AS[row] = sc;
    float inv = 1.0f / sc;
    device char *dst = AQ + ulong(row) * K;
    for (uint k = lane * 8; k < K; k += 256) {
        ulong ao = ulong(row) * K + k;
        float4 a = rint(clamp(quant_load_x_f4_dyn(A, ao, p.x_f16) * inv, -127.0f, 127.0f));
        float4 b = rint(clamp(quant_load_x_f4_dyn(A, ao + 4, p.x_f16) * inv, -127.0f, 127.0f));
        *reinterpret_cast<device char4 *>(dst + k)     = char4(int4(a));
        *reinterpret_cast<device char4 *>(dst + k + 4) = char4(int4(b));
    }
}

inline uchar quant_f32_to_ue8m0_ceil(float s) {
    if (s <= 0.0f || !isfinite(s)) return 1u;
    uint bits = as_type<uint>(s);
    int e = int((bits >> 23) & 0xffu);
    if ((bits & 0x7fffffu) != 0u) e += 1;
    return uchar(clamp(e, 1, 254));
}

inline uchar quant_encode_fp4_e2m1(float x) {
    uchar sign = (x < 0.0f) ? 8u : 0u;
    float a = fabs(x);
    uchar mag = (a < 0.25f) ? 0u :
                (a < 0.75f) ? 1u :
                (a < 1.25f) ? 2u :
                (a < 1.75f) ? 3u :
                (a < 2.50f) ? 4u :
                (a < 3.50f) ? 5u :
                (a < 5.00f) ? 6u : 7u;
    return sign | mag;
}

inline uchar quant_encode_fp8_e4m3(float x) {
    uint bits = as_type<uint>(x);
    uchar sign = uchar((bits >> 24) & 0x80u);
    float a = min(fabs(x), 448.0f);
    if (a < 0.015625f) {
        uint m = uint(clamp(rint(a * 512.0f), 0.0f, 8.0f));
        return sign | uchar(m);
    }
    uint ab = as_type<uint>(a);
    int e = int((ab >> 23) & 0xffu) - 127 + 7;
    uint frac = ab & 0x7fffffu;
    uint m = (frac + 0x080000u) >> 20;
    if (m >= 8u) { m = 0u; e += 1; }
    if (e >= 15 && m >= 7u) { e = 15; m = 6u; }
    return sign | uchar((uint(e) << 3) | m);
}

// Dynamic per-row FP8 E4M3 activation quantizer (for W8A8 FP8 x FP8 NAX).
kernel void quant_act_fp8_row(device const uchar *A [[buffer(0)]],
                              device uchar *AQ [[buffer(1)]],
                              device float *AS [[buffer(2)]],
                              constant QuantMatParams &p [[buffer(3)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    if (row >= p.M) return;
    uint K = p.K;
    float amax = 0.0f;
    for (uint k = lane * 8; k < K; k += 256) {
        ulong ao = ulong(row) * K + k;
        float4 a = quant_load_x_f4_dyn(A, ao, p.x_f16);
        float4 b = quant_load_x_f4_dyn(A, ao + 4, p.x_f16);
        amax = max(amax, max(max(abs(a.x), abs(a.y)), max(abs(a.z), abs(a.w))));
        amax = max(amax, max(max(abs(b.x), abs(b.y)), max(abs(b.z), abs(b.w))));
    }
    amax = simd_max(amax);
    float sc = amax > 0.0f ? (amax / 448.0f) : 1.0f;
    if (lane == 0) AS[row] = sc;
    float inv = 1.0f / sc;
    device uchar *dst = AQ + ulong(row) * K;
    for (uint k = lane * 8; k < K; k += 256) {
        ulong ao = ulong(row) * K + k;
        float4 a = quant_load_x_f4_dyn(A, ao, p.x_f16) * inv;
        float4 b = quant_load_x_f4_dyn(A, ao + 4, p.x_f16) * inv;
        dst[k + 0] = quant_encode_fp8_e4m3(a.x); dst[k + 1] = quant_encode_fp8_e4m3(a.y);
        dst[k + 2] = quant_encode_fp8_e4m3(a.z); dst[k + 3] = quant_encode_fp8_e4m3(a.w);
        dst[k + 4] = quant_encode_fp8_e4m3(b.x); dst[k + 5] = quant_encode_fp8_e4m3(b.y);
        dst[k + 6] = quant_encode_fp8_e4m3(b.z); dst[k + 7] = quant_encode_fp8_e4m3(b.w);
    }
}

// Dynamic OCP MXFP8 (group-32 UE8M0 + E4M3) activation quantizer (1 simdgroup = 1 group of 32).
kernel void quant_act_mxfp8(device const uchar *A [[buffer(0)]],
                            device uchar *AQ [[buffer(1)]],
                            device uchar *AS [[buffer(2)]],
                            constant QuantMatParams &p [[buffer(3)]],
                            uint2 tgid [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint g = tgid.x;
    uint row = tgid.y;
    uint groups = p.K >> 5;
    if (row >= p.M || g >= groups) return;
    ulong idx = ulong(row) * p.K + ulong(g) * 32u + lane;
    float v = p.x_f16 ? float(reinterpret_cast<device const half *>(A)[idx])
                      : reinterpret_cast<device const float *>(A)[idx];
    float amax = simd_max(fabs(v));
    uchar e = quant_f32_to_ue8m0_ceil(amax / 448.0f);
    if (lane == 0) AS[ulong(row) * groups + g] = e;
    float inv = 1.0f / quant_ue8m0_to_float(e);
    AQ[idx] = quant_encode_fp8_e4m3(v * inv);
}

// Dynamic OCP MXFP4 (group-32 UE8M0 + E2M1) activation quantizer (1 simdgroup = 1 group of 32).
kernel void quant_act_mxfp4(device const uchar *A [[buffer(0)]],
                            device uchar *AQ [[buffer(1)]],
                            device uchar *AS [[buffer(2)]],
                            constant QuantMatParams &p [[buffer(3)]],
                            uint2 tgid [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint g = tgid.x;
    uint row = tgid.y;
    uint groups = p.K >> 5;
    if (row >= p.M || g >= groups) return;
    ulong idx = ulong(row) * p.K + ulong(g) * 32u + lane;
    float v = p.x_f16 ? float(reinterpret_cast<device const half *>(A)[idx])
                      : reinterpret_cast<device const float *>(A)[idx];
    float amax = simd_max(fabs(v));
    uchar e = quant_f32_to_ue8m0_ceil(amax / 6.0f);
    if (lane == 0) AS[ulong(row) * groups + g] = e;
    float inv = 1.0f / quant_ue8m0_to_float(e);
    uchar q = quant_encode_fp4_e2m1(v * inv);
    uchar q_hi = simd_shuffle_down(q, 1);
    if ((lane & 1u) == 0u) {
        AQ[ulong(row) * (p.K >> 1) + ulong(g) * 16u + (lane >> 1)] = q | (q_hi << 4);
    }
}

struct QuantActPostParams {
    uint count;
    float scale;
    ulong stop_addr;
};

// Post-projection scaled SiLU in-place (for Qwen4 hyperconnection down->up).
kernel void quant_apply_silu_scale(device float *Y [[buffer(0)]],
                                   constant QuantActPostParams &p [[buffer(1)]],
                                   uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count || (p.stop_addr != 0ul && *reinterpret_cast<device const uint *>(p.stop_addr) != 0u)) return;
    float x = Y[gid] * p.scale;
    Y[gid] = x / (1.0f + exp(-x));
}

// Post-projection Mistral 5 clamped squared ReLU in-place (f32 -> f32).
kernel void quant_apply_m5_clamp_f32(device float *Y [[buffer(0)]],
                                     constant QuantActPostParams &p [[buffer(1)]],
                                     uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count || (p.stop_addr != 0ul && *reinterpret_cast<device const uint *>(p.stop_addr) != 0u)) return;
    float x = Y[gid];
    if (x <= 0.0f) { Y[gid] = 0.0f; return; }
    float t = p.scale * tanh(x / p.scale);
    Y[gid] = t * t;
}

// Post-projection Mistral 5 clamped squared ReLU (f32 -> f16 for prefill FFN).
kernel void quant_apply_m5_clamp_f32_to_f16(device const float *src [[buffer(0)]],
                                            device half *dst [[buffer(1)]],
                                            constant QuantActPostParams &p [[buffer(2)]],
                                            uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count || (p.stop_addr != 0ul && *reinterpret_cast<device const uint *>(p.stop_addr) != 0u)) return;
    float x = src[gid];
    if (x <= 0.0f) { dst[gid] = half(0.0f); return; }
    float t = p.scale * tanh(x / p.scale);
    dst[gid] = half(t * t);
}

// ============================================================================
// 4. METAL 4.1 NAX HARDWARE MATMUL2D & FUSED SwiGLU KERNELS (M >= 1..2048+)
//    - Supports Split-K via tgid.z (saturates all 40 M5 Max cores on small N!)
//    - Hardware multi-plane tensor_blockwise for MXFP4/MXFP8/MXINT4/MXINT8
//    - Hardware Fused SwiGLU (500 GB/s MXFP8, 395 GB/s MXINT4, 352 GB/s MXFP4!)
// ============================================================================
#if __METAL_VERSION__ >= 410 && defined(__HAVE_TENSOR__) && defined(__HAVE_TENSOR_MULTIPLANE__) && defined(__HAVE_PACKED_NUMERIC__)

template <class T, int BM, int BN>
inline void quant_nax_dense_impl(device T *A, device T *W, device float *C,
                                 constant QuantMatParams &p, uint3 tgid) {
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(p.M) - m0), n_rem = min(BN, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;
    int K = int(p.K), N = int(p.N);
    int splits = max(1, int(p.splits));
    int k_chunk = K / splits;
    int k0 = int(tgid.z) * k_chunk;
    auto tA = tensor<device T, dextents<int, 2>, tensor_inline>(
        A + ulong(m0) * K + k0, dextents<int, 2>(k_chunk, m_rem), array<int, 2>{1, K});
    auto tB = tensor<device T, dextents<int, 2>, tensor_inline>(
        W + ulong(n0) * K + k0, dextents<int, 2>(k_chunk, n_rem), array<int, 2>{1, K});
    device float *dst = C + ulong(tgid.z) * p.M * N;
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(
        dst + ulong(m0) * N + n0, dextents<int, 2>(n_rem, m_rem), array<int, 2>{1, N});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    op.run(tA, tB, tC);
}
kernel void quant_nax_fp16_16x64(device half *A [[buffer(0)]], device half *W [[buffer(1)]], device float *C [[buffer(2)]],
                                 constant QuantMatParams &p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    quant_nax_dense_impl<half, 16, 64>(A, W, C, p, tgid);
}
kernel void quant_nax_fp16_64x64(device half *A [[buffer(0)]], device half *W [[buffer(1)]], device float *C [[buffer(2)]],
                                 constant QuantMatParams &p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    quant_nax_dense_impl<half, 64, 64>(A, W, C, p, tgid);
}
kernel void quant_nax_bf16_16x64(device bfloat *A [[buffer(0)]], device bfloat *W [[buffer(1)]], device float *C [[buffer(2)]],
                                 constant QuantMatParams &p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    quant_nax_dense_impl<bfloat, 16, 64>(A, W, C, p, tgid);
}
kernel void quant_nax_bf16_64x64(device bfloat *A [[buffer(0)]], device bfloat *W [[buffer(1)]], device float *C [[buffer(2)]],
                                 constant QuantMatParams &p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    quant_nax_dense_impl<bfloat, 64, 64>(A, W, C, p, tgid);
}

// Per-row scaled W8A16 NAX (INT8-row & NVFP8) with Split-K support
template <class WType, int BM, int BN>
inline void quant_nax_row_w8a16_impl(device half *A, device uchar *W_raw, device const float *S,
                                     device float *C, constant QuantMatParams &p, uint3 tgid) {
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(p.M) - m0), n_rem = min(BN, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;
    int K = int(p.K), N = int(p.N);
    int splits = max(1, int(p.splits));
    int k_chunk = K / splits;
    int k0 = int(tgid.z) * k_chunk;
    auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
        A + ulong(m0) * K + k0, dextents<int, 2>(k_chunk, m_rem), array<int, 2>{1, K});
    using WPtr = typename tensor<device WType, dextents<int, 2>, tensor_inline>::data_handle_type;
    auto tB = tensor<device WType, dextents<int, 2>, tensor_inline>(
        reinterpret_cast<WPtr>(W_raw + ulong(n0) * K + k0), dextents<int, 2>(k_chunk, n_rem), array<int, 2>{1, K});
    device float *dst = C + ulong(tgid.z) * p.M * N;
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(
        dst + ulong(m0) * N + n0, dextents<int, 2>(n_rem, m_rem), array<int, 2>{1, N});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    if (splits > 1) {
        // Apply per-row scale once in quant_reduce_splitk_row.
        op.run(tA, tB, tC);
        return;
    }
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cT);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            int col = n0 + cT.get_multidimensional_index(i)[0];
            if (col < N) cT[i] *= S[col];
        }
    }
    cT.store(tC);
}
kernel void quant_nax_int8_row_16x64(device half *A [[buffer(0)]], device uchar *W [[buffer(1)]],
                                     device const float *S [[buffer(2)]], device float *C [[buffer(3)]],
                                     constant QuantMatParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    quant_nax_row_w8a16_impl<int8_t, 16, 64>(A, W, S, C, p, tgid);
}
kernel void quant_nax_int8_row_64x64(device half *A [[buffer(0)]], device uchar *W [[buffer(1)]],
                                     device const float *S [[buffer(2)]], device float *C [[buffer(3)]],
                                     constant QuantMatParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    quant_nax_row_w8a16_impl<int8_t, 64, 64>(A, W, S, C, p, tgid);
}
kernel void quant_nax_nvfp8_16x64(device half *A [[buffer(0)]], device uchar *W [[buffer(1)]],
                                  device const float *S [[buffer(2)]], device float *C [[buffer(3)]],
                                  constant QuantMatParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    quant_nax_row_w8a16_impl<metal_fp8_e4m3_format, 16, 64>(A, W, S, C, p, tgid);
}
kernel void quant_nax_nvfp8_64x64(device half *A [[buffer(0)]], device uchar *W [[buffer(1)]],
                                  device const float *S [[buffer(2)]], device float *C [[buffer(3)]],
                                  constant QuantMatParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    quant_nax_row_w8a16_impl<metal_fp8_e4m3_format, 64, 64>(A, W, S, C, p, tgid);
}

// Per-row scaled W4A16 NAX (Int4Row) with Split-K support
template <int BM, int BN>
inline void quant_nax_row_w4a16_impl(device half *A, device uchar *W_raw, device const float *S,
                                     device float *C, constant QuantMatParams &p, uint3 tgid) {
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(p.M) - m0), n_rem = min(BN, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;
    int K = int(p.K), N = int(p.N);
    int splits = max(1, int(p.splits));
    int k_chunk = K / splits;
    int k0 = int(tgid.z) * k_chunk;
    auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
        A + ulong(m0) * K + k0, dextents<int, 2>(k_chunk, m_rem), array<int, 2>{1, K});
    using WPtr = typename tensor<device int4b_format, dextents<int, 2>, tensor_inline>::data_handle_type;
    auto tB = tensor<device int4b_format, dextents<int, 2>, tensor_inline>(
        reinterpret_cast<WPtr>(W_raw + ulong(n0) * (K >> 1) + (k0 >> 1)),
        dextents<int, 2>(k_chunk, n_rem), array<int, 2>{1, K});
    device float *dst = C + ulong(tgid.z) * p.M * N;
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(
        dst + ulong(m0) * N + n0, dextents<int, 2>(n_rem, m_rem), array<int, 2>{1, N});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    if (splits > 1) {
        op.run(tA, tB, tC);
        return;
    }
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cT);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            int col = n0 + cT.get_multidimensional_index(i)[0];
            if (col < N) cT[i] *= S[col];
        }
    }
    cT.store(tC);
}
kernel void quant_nax_int4_row_16x64(device half *A [[buffer(0)]], device uchar *W [[buffer(1)]],
                                     device const float *S [[buffer(2)]], device float *C [[buffer(3)]],
                                     constant QuantMatParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    quant_nax_row_w4a16_impl<16, 64>(A, W, S, C, p, tgid);
}
kernel void quant_nax_int4_row_64x64(device half *A [[buffer(0)]], device uchar *W [[buffer(1)]],
                                     device const float *S [[buffer(2)]], device float *C [[buffer(3)]],
                                     constant QuantMatParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    quant_nax_row_w4a16_impl<64, 64>(A, W, S, C, p, tgid);
}

// 120-TOPS INT8 x INT8 -> INT32 NAX with coalesced TG dequant epilogue
template <int BM, int BN>
inline void quant_nax_int8_i32_impl(device int8_t *A, device const float *SA,
                                    device int8_t *W, device const float *SW,
                                    device float *C, constant QuantMatParams &p,
                                    threadgroup int32_t *C_tg, uint2 tgid, uint tid) {
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(p.M) - m0), n_rem = min(BN, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;
    int K = int(p.K), N = int(p.N);
    auto tA = tensor<device int8_t, dextents<int, 2>, tensor_inline>(A + ulong(m0) * K, dextents<int, 2>(K, m_rem));
    auto tB = tensor<device int8_t, dextents<int, 2>, tensor_inline>(W + ulong(n0) * K, dextents<int, 2>(K, n_rem));
    auto tC_tg = tensor<threadgroup int32_t, dextents<int, 2>, tensor_inline>(C_tg, dextents<int, 2>(BN, BM));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    op.run(tA, tB, tC_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_v4 = uint(m_rem) * (BN / 4);
    for (uint idx = tid; idx < total_v4; idx += 128) {
        uint r = idx / (BN / 4);
        uint c4 = (idx % (BN / 4)) * 4;
        if (int(c4) + 3 < n_rem) {
            int4 iv = *reinterpret_cast<threadgroup const int4 *>(C_tg + r * BN + c4);
            float4 sw = *reinterpret_cast<device const float4 *>(SW + n0 + c4);
            *reinterpret_cast<device float4 *>(C + ulong(m0 + r) * N + n0 + c4) = float4(iv) * (SA[m0 + r] * sw);
        } else {
            for (uint j = 0; j < 4 && int(c4 + j) < n_rem; ++j) {
                C[ulong(m0 + r) * N + n0 + c4 + j] = float(C_tg[r * BN + c4 + j]) * (SA[m0 + r] * SW[n0 + c4 + j]);
            }
        }
    }
}
kernel void quant_nax_int8_i32_64x64(device int8_t *A [[buffer(0)]], device const float *SA [[buffer(1)]],
                                     device int8_t *W [[buffer(2)]], device const float *SW [[buffer(3)]],
                                     device float *C [[buffer(4)]], constant QuantMatParams &p [[buffer(5)]],
                                     uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int32_t C_tg[64 * 64];
    quant_nax_int8_i32_impl<64, 64>(A, SA, W, SW, C, p, C_tg, tgid, tid);
}
kernel void quant_nax_int8_i32_128x64(device int8_t *A [[buffer(0)]], device const float *SA [[buffer(1)]],
                                      device int8_t *W [[buffer(2)]], device const float *SW [[buffer(3)]],
                                      device float *C [[buffer(4)]], constant QuantMatParams &p [[buffer(5)]],
                                      uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int32_t C_tg[128 * 64];
    quant_nax_int8_i32_impl<128, 64>(A, SA, W, SW, C, p, C_tg, tgid, tid);
}

// Hardware W4A8: INT8 x INT4 -> INT32 NAX (~90 TOPS on M5 Max!) with coalesced TG dequant epilogue
template <int BM, int BN>
inline void quant_nax_int8_int4_i32_impl(device int8_t *A, device const float *SA,
                                         device uchar *W, device const float *SW,
                                         device float *C, constant QuantMatParams &p,
                                         threadgroup int32_t *C_tg, uint2 tgid, uint tid) {
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(p.M) - m0), n_rem = min(BN, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;
    int K = int(p.K), N = int(p.N);
    auto tA = tensor<device int8_t, dextents<int, 2>, tensor_inline>(A + ulong(m0) * K, dextents<int, 2>(K, m_rem));
    using BPtr = typename tensor<device int4b_format, dextents<int, 2>, tensor_inline>::data_handle_type;
    auto tB = tensor<device int4b_format, dextents<int, 2>, tensor_inline>(
        reinterpret_cast<BPtr>(W + ulong(n0) * (K >> 1)), dextents<int, 2>(K, n_rem));
    auto tC_tg = tensor<threadgroup int32_t, dextents<int, 2>, tensor_inline>(C_tg, dextents<int, 2>(BN, BM));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    op.run(tA, tB, tC_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_v4 = uint(m_rem) * (BN / 4);
    for (uint idx = tid; idx < total_v4; idx += 128) {
        uint r = idx / (BN / 4);
        uint c4 = (idx % (BN / 4)) * 4;
        if (int(c4) + 3 < n_rem) {
            int4 iv = *reinterpret_cast<threadgroup const int4 *>(C_tg + r * BN + c4);
            float4 sw = *reinterpret_cast<device const float4 *>(SW + n0 + c4);
            *reinterpret_cast<device float4 *>(C + ulong(m0 + r) * N + n0 + c4) = float4(iv) * (SA[m0 + r] * sw);
        } else {
            for (uint j = 0; j < 4 && int(c4 + j) < n_rem; ++j) {
                C[ulong(m0 + r) * N + n0 + c4 + j] = float(C_tg[r * BN + c4 + j]) * (SA[m0 + r] * SW[n0 + c4 + j]);
            }
        }
    }
}
kernel void quant_nax_int8_int4_i32_64x64(device int8_t *A [[buffer(0)]], device const float *SA [[buffer(1)]],
                                          device uchar *W [[buffer(2)]], device const float *SW [[buffer(3)]],
                                          device float *C [[buffer(4)]], constant QuantMatParams &p [[buffer(5)]],
                                          uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int32_t C_tg[64 * 64];
    quant_nax_int8_int4_i32_impl<64, 64>(A, SA, W, SW, C, p, C_tg, tgid, tid);
}
kernel void quant_nax_int8_int4_i32_128x64(device int8_t *A [[buffer(0)]], device const float *SA [[buffer(1)]],
                                           device uchar *W [[buffer(2)]], device const float *SW [[buffer(3)]],
                                           device float *C [[buffer(4)]], constant QuantMatParams &p [[buffer(5)]],
                                           uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int32_t C_tg[128 * 64];
    quant_nax_int8_int4_i32_impl<128, 64>(A, SA, W, SW, C, p, C_tg, tgid, tid);
}

// Hardware W8A8 FP8 x FP8 -> F32 NAX (per-row scaled NvFp8)
kernel void quant_nax_fp8_fp8_64x64(device uchar *A [[buffer(0)]], device const float *SA [[buffer(1)]],
                                    device uchar *W [[buffer(2)]], device const float *SW [[buffer(3)]],
                                    device float *C [[buffer(4)]], constant QuantMatParams &p [[buffer(5)]],
                                    uint2 tgid [[threadgroup_position_in_grid]]) {
    constexpr int BM = 64, BN = 64;
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(p.M) - m0), n_rem = min(BN, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;
    int K = int(p.K), N = int(p.N);
    using FPtr = typename tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline>::data_handle_type;
    auto tA = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline>(
        reinterpret_cast<FPtr>(A + ulong(m0) * K), dextents<int, 2>(K, m_rem));
    auto tB = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline>(
        reinterpret_cast<FPtr>(W + ulong(n0) * K), dextents<int, 2>(K, n_rem));
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(
        C + ulong(m0) * N + n0, dextents<int, 2>(n_rem, m_rem), array<int, 2>{1, N});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cT);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int col = n0 + idx[0];
            int row = m0 + idx[1];
            if (col < N && row < int(p.M)) cT[i] *= SA[row] * SW[col];
        }
    }
    cT.store(tC);
}

// Hardware W8A8 MXFP8 x MXFP8 -> F32 and W4A4 MXFP4 x MXFP4 -> F32 NAX
template <class EType, int Bits>
inline void quant_nax_mx_aa_impl(device uchar *A, device uchar *AS,
                                 device uchar *W, device uchar *WS,
                                 device float *C, constant QuantMatParams &p, uint2 tgid) {
    constexpr int BM = 64, BN = 64;
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(p.M) - m0), n_rem = min(BN, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;
    int K = int(p.K), N = int(p.N);
    auto a_sc = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(
        AS + ulong(m0) * (K >> 5));
    auto b_sc = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(
        WS + ulong(n0) * (K >> 5));
    using TPtr = typename tensor<device EType, dextents<int, 2>, tensor_inline,
                                 tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>::data_handle_type;
    ulong row_bytes = (Bits == 4) ? (ulong(K) >> 1) : ulong(K);
    auto tA = tensor<device EType, dextents<int, 2>, tensor_inline,
                     tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        reinterpret_cast<TPtr>(A + ulong(m0) * row_bytes), dextents<int, 2>(K, m_rem), array<int, 2>{1, K}, a_sc);
    auto tB = tensor<device EType, dextents<int, 2>, tensor_inline,
                     tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        reinterpret_cast<TPtr>(W + ulong(n0) * row_bytes), dextents<int, 2>(K, n_rem), array<int, 2>{1, K}, b_sc);
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(
        C + ulong(m0) * N + n0, dextents<int, 2>(n_rem, m_rem), array<int, 2>{1, N});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    op.run(tA, tB, tC);
}
kernel void quant_nax_mxfp8_mxfp8_64x64(device uchar *A [[buffer(0)]], device uchar *AS [[buffer(1)]],
                                        device uchar *W [[buffer(2)]], device uchar *WS [[buffer(3)]],
                                        device float *C [[buffer(4)]], constant QuantMatParams &p [[buffer(5)]],
                                        uint2 tgid [[threadgroup_position_in_grid]]) {
    quant_nax_mx_aa_impl<metal_fp8_e4m3_format, 8>(A, AS, W, WS, C, p, tgid);
}
kernel void quant_nax_mxfp4_mxfp4_64x64(device uchar *A [[buffer(0)]], device uchar *AS [[buffer(1)]],
                                        device uchar *W [[buffer(2)]], device uchar *WS [[buffer(3)]],
                                        device float *C [[buffer(4)]], constant QuantMatParams &p [[buffer(5)]],
                                        uint2 tgid [[threadgroup_position_in_grid]]) {
    quant_nax_mx_aa_impl<metal_fp4_e2m1_format, 4>(A, AS, W, WS, C, p, tgid);
}

// Hardware Multi-Plane MX W{4,8}A16 NAX (MXFP4, MXFP8, MXINT4, MXINT8) with Split-K!
template <class WType, int WBits, int BM, int BN>
inline void quant_nax_mx_wa16_impl(device half *A, device uchar *W, device uchar *WS,
                                   device float *C, constant QuantMatParams &p, uint3 tgid) {
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(p.M) - m0), n_rem = min(BN, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;
    int K = int(p.K), N = int(p.N);
    int splits = max(1, int(p.splits));
    int k_chunk = K / splits;
    int k0 = int(tgid.z) * k_chunk;
    auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
        A + ulong(m0) * K + k0, dextents<int, 2>(k_chunk, m_rem), array<int, 2>{1, K});
    auto b_scales = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(
        WS + ulong(n0) * (K >> 5) + (k0 >> 5));
    using WPtr = typename tensor<device WType, dextents<int, 2>, tensor_inline,
                                 tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>::data_handle_type;
    ulong w_row_bytes = (WBits == 4) ? (ulong(K) >> 1) : ulong(K);
    ulong k0_bytes = (WBits == 4) ? (ulong(k0) >> 1) : ulong(k0);
    auto tB = tensor<device WType, dextents<int, 2>, tensor_inline,
                     tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        reinterpret_cast<WPtr>(W + ulong(n0) * w_row_bytes + k0_bytes),
        dextents<int, 2>(k_chunk, n_rem), array<int, 2>{1, K}, b_scales);
    device float *dst = C + ulong(tgid.z) * p.M * N;
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(
        dst + ulong(m0) * N + n0, dextents<int, 2>(n_rem, m_rem), array<int, 2>{1, N});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    op.run(tA, tB, tC);
}
kernel void quant_nax_mxfp4_16x64(device half *A [[buffer(0)]], device uchar *W [[buffer(1)]],
                                  device uchar *WS [[buffer(2)]], device float *C [[buffer(3)]],
                                  constant QuantMatParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    quant_nax_mx_wa16_impl<metal_fp4_e2m1_format, 4, 16, 64>(A, W, WS, C, p, tgid);
}
kernel void quant_nax_mxfp4_64x64(device half *A [[buffer(0)]], device uchar *W [[buffer(1)]],
                                  device uchar *WS [[buffer(2)]], device float *C [[buffer(3)]],
                                  constant QuantMatParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    quant_nax_mx_wa16_impl<metal_fp4_e2m1_format, 4, 64, 64>(A, W, WS, C, p, tgid);
}
kernel void quant_nax_mxfp8_16x64(device half *A [[buffer(0)]], device uchar *W [[buffer(1)]],
                                  device uchar *WS [[buffer(2)]], device float *C [[buffer(3)]],
                                  constant QuantMatParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    quant_nax_mx_wa16_impl<metal_fp8_e4m3_format, 8, 16, 64>(A, W, WS, C, p, tgid);
}
kernel void quant_nax_mxfp8_64x64(device half *A [[buffer(0)]], device uchar *W [[buffer(1)]],
                                  device uchar *WS [[buffer(2)]], device float *C [[buffer(3)]],
                                  constant QuantMatParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    quant_nax_mx_wa16_impl<metal_fp8_e4m3_format, 8, 64, 64>(A, W, WS, C, p, tgid);
}
kernel void quant_nax_mxint4_16x64(device half *A [[buffer(0)]], device uchar *W [[buffer(1)]],
                                   device uchar *WS [[buffer(2)]], device float *C [[buffer(3)]],
                                   constant QuantMatParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    quant_nax_mx_wa16_impl<int4b_format, 4, 16, 64>(A, W, WS, C, p, tgid);
}
kernel void quant_nax_mxint4_64x64(device half *A [[buffer(0)]], device uchar *W [[buffer(1)]],
                                   device uchar *WS [[buffer(2)]], device float *C [[buffer(3)]],
                                   constant QuantMatParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    quant_nax_mx_wa16_impl<int4b_format, 4, 64, 64>(A, W, WS, C, p, tgid);
}
kernel void quant_nax_mxint8_16x64(device half *A [[buffer(0)]], device uchar *W [[buffer(1)]],
                                   device uchar *WS [[buffer(2)]], device float *C [[buffer(3)]],
                                   constant QuantMatParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    quant_nax_mx_wa16_impl<int8_t, 8, 16, 64>(A, W, WS, C, p, tgid);
}
kernel void quant_nax_mxint8_64x64(device half *A [[buffer(0)]], device uchar *W [[buffer(1)]],
                                   device uchar *WS [[buffer(2)]], device float *C [[buffer(3)]],
                                   constant QuantMatParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    quant_nax_mx_wa16_impl<int8_t, 8, 64, 64>(A, W, WS, C, p, tgid);
}

// Double-buffered BN=64, BK=64 Hybrid TG-Dequant + FP16 NAX for NVFP4, INT4 Affine g64,
// and INT8 Affine g64 (1 barrier/K-step, 2x wider BN=64, Split-K support).
template <int MODE>
inline void quant_hybrid_load_tile(device const uchar *W, device const uchar *S_raw, device const uchar *B_raw,
                                   threadgroup half *W_tg, int n0, int k, uint N, uint K, uint tid) {
    constexpr int BK = 64;
    uint r_base = tid >> 2;  // 0..31
    uint chunk  = tid & 3;   // 0..3 (16 elems each)
    #pragma clang loop unroll(full)
    for (uint pass = 0; pass < 2; ++pass) {
        uint r_local = r_base + pass * 32u;
        uint row_g = min(uint(n0) + r_local, N - 1);
        threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * BK + chunk * 16);
        if constexpr (MODE == 0) {
            uint G = K >> 4;
            device const ushort *w_row = reinterpret_cast<device const ushort *>(W + ulong(row_g) * (K >> 1));
            half sc = quant_decode_fp8_e4m3(S_raw[ulong(row_g) * G + (uint(k) >> 4) + chunk]);
            ushort4 pk = *reinterpret_cast<device const ushort4 *>(w_row + ((k + chunk * 16) >> 2));
            dst4[0] = quant_decode_fp4_u16(pk.x) * sc;
            dst4[1] = quant_decode_fp4_u16(pk.y) * sc;
            dst4[2] = quant_decode_fp4_u16(pk.z) * sc;
            dst4[3] = quant_decode_fp4_u16(pk.w) * sc;
        } else if constexpr (MODE == 1) {
            uint G = K >> 6;
            device const ushort *w_row = reinterpret_cast<device const ushort *>(W + ulong(row_g) * (K >> 1));
            half sc = half(reinterpret_cast<device const bfloat *>(S_raw)[ulong(row_g) * G + (uint(k) >> 6)]);
            half bi = half(reinterpret_cast<device const bfloat *>(B_raw)[ulong(row_g) * G + (uint(k) >> 6)]);
            ushort4 pk = *reinterpret_cast<device const ushort4 *>(w_row + ((k + chunk * 16) >> 2));
            dst4[0] = quant_decode_u4_u16(pk.x) * sc + bi;
            dst4[1] = quant_decode_u4_u16(pk.y) * sc + bi;
            dst4[2] = quant_decode_u4_u16(pk.z) * sc + bi;
            dst4[3] = quant_decode_u4_u16(pk.w) * sc + bi;
        } else {
            uint G = K >> 6;
            device const uchar4 *src4 = reinterpret_cast<device const uchar4 *>(W + ulong(row_g) * K + k + chunk * 16);
            half sc = half(reinterpret_cast<device const bfloat *>(S_raw)[ulong(row_g) * G + (uint(k) >> 6)]);
            half bi = half(reinterpret_cast<device const bfloat *>(B_raw)[ulong(row_g) * G + (uint(k) >> 6)]);
            dst4[0] = half4(src4[0]) * sc + bi;
            dst4[1] = half4(src4[1]) * sc + bi;
            dst4[2] = half4(src4[2]) * sc + bi;
            dst4[3] = half4(src4[3]) * sc + bi;
        }
    }
}

template <int MODE, int BM> // 0=nvfp4, 1=int4_g64, 2=int8_g64
inline void quant_nax_hybrid_impl(device half *A, device const uchar *W,
                                  device const uchar *S_raw, device const uchar *B_raw,
                                  device float *C, constant QuantMatParams &p,
                                  threadgroup half (*W_tg)[64 * 64], uint3 tgid, uint tid) {
    constexpr int BN = 64, BK = 64;
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(p.M) - m0), n_rem = min(BN, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;
    int K = int(p.K), N = int(p.N);
    int splits = max(1, int(p.splits));
    int k_chunk = K / splits;
    int k0 = int(tgid.z) * k_chunk;
    int k_end = k0 + k_chunk;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA_proto = tensor<device half, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(BK, m_rem), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(W_tg[0], dextents<int, 2>(BK, BN));
    auto tW1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(W_tg[1], dextents<int, 2>(BK, BN));
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA_proto), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    quant_hybrid_load_tile<MODE>(W, S_raw, B_raw, W_tg[0], n0, k0, p.N, p.K, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (int k = k0; k < k_end; k += BK) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            A + ulong(m0) * K + k, dextents<int, 2>(BK, m_rem), array<int, 2>{1, K});
        if (buf == 0) op.run(tA, tW0, cT);
        else          op.run(tA, tW1, cT);
        int next_k = k + BK;
        if (next_k < k_end) {
            quant_hybrid_load_tile<MODE>(W, S_raw, B_raw, W_tg[buf ^ 1], n0, next_k, p.N, p.K, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    if constexpr (MODE == 0) {
        if (splits == 1) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cT[i] *= p.tensor_scale;
            }
        }
    }
    device float *dst = C + ulong(tgid.z) * p.M * N;
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(
        dst + ulong(m0) * N + n0, dextents<int, 2>(n_rem, m_rem), array<int, 2>{1, N});
    cT.store(tC);
}

kernel void quant_nax_nvfp4_hyb_16x64(device half *A [[buffer(0)]], device const uchar *W [[buffer(1)]],
                                      device const uchar *S [[buffer(2)]], device float *C [[buffer(3)]],
                                      constant QuantMatParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    quant_nax_hybrid_impl<0, 16>(A, W, S, S, C, p, W_tg, tgid, tid);
}
kernel void quant_nax_nvfp4_hyb_64x64(device half *A [[buffer(0)]], device const uchar *W [[buffer(1)]],
                                      device const uchar *S [[buffer(2)]], device float *C [[buffer(3)]],
                                      constant QuantMatParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    quant_nax_hybrid_impl<0, 64>(A, W, S, S, C, p, W_tg, tgid, tid);
}
kernel void quant_nax_int4_g64_hyb_16x64(device half *A [[buffer(0)]], device const uchar *W [[buffer(1)]],
                                         device const uchar *S [[buffer(2)]], device const uchar *B [[buffer(3)]],
                                         device float *C [[buffer(4)]], constant QuantMatParams &p [[buffer(5)]],
                                         uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    quant_nax_hybrid_impl<1, 16>(A, W, S, B, C, p, W_tg, tgid, tid);
}
kernel void quant_nax_int4_g64_hyb_64x64(device half *A [[buffer(0)]], device const uchar *W [[buffer(1)]],
                                         device const uchar *S [[buffer(2)]], device const uchar *B [[buffer(3)]],
                                         device float *C [[buffer(4)]], constant QuantMatParams &p [[buffer(5)]],
                                         uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    quant_nax_hybrid_impl<1, 64>(A, W, S, B, C, p, W_tg, tgid, tid);
}
kernel void quant_nax_int8_g64_hyb_16x64(device half *A [[buffer(0)]], device const uchar *W [[buffer(1)]],
                                         device const uchar *S [[buffer(2)]], device const uchar *B [[buffer(3)]],
                                         device float *C [[buffer(4)]], constant QuantMatParams &p [[buffer(5)]],
                                         uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    quant_nax_hybrid_impl<2, 16>(A, W, S, B, C, p, W_tg, tgid, tid);
}
kernel void quant_nax_int8_g64_hyb_64x64(device half *A [[buffer(0)]], device const uchar *W [[buffer(1)]],
                                         device const uchar *S [[buffer(2)]], device const uchar *B [[buffer(3)]],
                                         device float *C [[buffer(4)]], constant QuantMatParams &p [[buffer(5)]],
                                         uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    quant_nax_hybrid_impl<2, 64>(A, W, S, B, C, p, W_tg, tgid, tid);
}

// High-occupancy BM=128, BN=64, BK=32 double-buffered Hybrid TG-Dequant + FP16 NAX:
// 8 KiB TG mem (2x occupancy!) + 2x weight-dequant reuse across 128 A rows for fast prefill!
template <int MODE>
inline void quant_hybrid_load_tile_32(device const uchar *W, device const uchar *S_raw, device const uchar *B_raw,
                                      threadgroup half *W_tg, int n0, int k, uint N, uint K, uint tid) {
    constexpr int BK = 32;
    uint r_local = tid >> 1;  // 0..63 (all 64 rows in 1 pass!)
    uint chunk   = tid & 1;   // 0..1 (16 elems each = 32 total)
    uint row_g = min(uint(n0) + r_local, N - 1);
    threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * BK + chunk * 16);
    if constexpr (MODE == 0) {
        uint G = K >> 4;
        device const ushort *w_row = reinterpret_cast<device const ushort *>(W + ulong(row_g) * (K >> 1));
        half sc = kQuantFp8E4M3[S_raw[ulong(row_g) * G + (uint(k) >> 4) + chunk]];
        ushort4 pk = *reinterpret_cast<device const ushort4 *>(w_row + ((k + chunk * 16) >> 2));
        dst4[0] = quant_decode_fp4_u16(pk.x) * sc;
        dst4[1] = quant_decode_fp4_u16(pk.y) * sc;
        dst4[2] = quant_decode_fp4_u16(pk.z) * sc;
        dst4[3] = quant_decode_fp4_u16(pk.w) * sc;
    } else if constexpr (MODE == 1) {
        uint G = K >> 6;
        device const ushort *w_row = reinterpret_cast<device const ushort *>(W + ulong(row_g) * (K >> 1));
        half sc = half(reinterpret_cast<device const bfloat *>(S_raw)[ulong(row_g) * G + (uint(k) >> 6)]);
        half bi = half(reinterpret_cast<device const bfloat *>(B_raw)[ulong(row_g) * G + (uint(k) >> 6)]);
        ushort4 pk = *reinterpret_cast<device const ushort4 *>(w_row + ((k + chunk * 16) >> 2));
        dst4[0] = quant_decode_u4_u16(pk.x) * sc + bi;
        dst4[1] = quant_decode_u4_u16(pk.y) * sc + bi;
        dst4[2] = quant_decode_u4_u16(pk.z) * sc + bi;
        dst4[3] = quant_decode_u4_u16(pk.w) * sc + bi;
    } else {
        uint G = K >> 6;
        device const uchar4 *src4 = reinterpret_cast<device const uchar4 *>(W + ulong(row_g) * K + k + chunk * 16);
        half sc = half(reinterpret_cast<device const bfloat *>(S_raw)[ulong(row_g) * G + (uint(k) >> 6)]);
        half bi = half(reinterpret_cast<device const bfloat *>(B_raw)[ulong(row_g) * G + (uint(k) >> 6)]);
        dst4[0] = half4(src4[0]) * sc + bi;
        dst4[1] = half4(src4[1]) * sc + bi;
        dst4[2] = half4(src4[2]) * sc + bi;
        dst4[3] = half4(src4[3]) * sc + bi;
    }
}

template <int MODE>
inline void quant_nax_hybrid_128x64_impl(device half *A, device const uchar *W,
                                         device const uchar *S_raw, device const uchar *B_raw,
                                         device float *C, constant QuantMatParams &p,
                                         threadgroup half (*W_tg)[64 * 32], uint3 tgid, uint tid) {
    constexpr int BM = 128, BN = 64, BK = 32;
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(p.M) - m0), n_rem = min(BN, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;
    int K = int(p.K), N = int(p.N);
    int splits = max(1, int(p.splits));
    int k_chunk = K / splits;
    int k0 = int(tgid.z) * k_chunk;
    int k_end = k0 + k_chunk;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA_proto = tensor<device half, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(BK, m_rem), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(W_tg[0], dextents<int, 2>(BK, BN));
    auto tW1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(W_tg[1], dextents<int, 2>(BK, BN));
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA_proto), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    quant_hybrid_load_tile_32<MODE>(W, S_raw, B_raw, W_tg[0], n0, k0, p.N, p.K, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (int k = k0; k < k_end; k += BK) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            A + ulong(m0) * K + k, dextents<int, 2>(BK, m_rem), array<int, 2>{1, K});
        if (buf == 0) op.run(tA, tW0, cT);
        else          op.run(tA, tW1, cT);
        int next_k = k + BK;
        if (next_k < k_end) {
            quant_hybrid_load_tile_32<MODE>(W, S_raw, B_raw, W_tg[buf ^ 1], n0, next_k, p.N, p.K, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    if constexpr (MODE == 0) {
        if (splits == 1) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cT[i] *= p.tensor_scale;
            }
        }
    }
    device float *dst = C + ulong(tgid.z) * p.M * N;
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(
        dst + ulong(m0) * N + n0, dextents<int, 2>(n_rem, m_rem), array<int, 2>{1, N});
    cT.store(tC);
}

kernel void quant_nax_nvfp4_hyb_128x64(device half *A [[buffer(0)]], device const uchar *W [[buffer(1)]],
                                       device const uchar *S [[buffer(2)]], device float *C [[buffer(3)]],
                                       constant QuantMatParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 32];
    quant_nax_hybrid_128x64_impl<0>(A, W, S, S, C, p, W_tg, tgid, tid);
}
kernel void quant_nax_int4_g64_hyb_128x64(device half *A [[buffer(0)]], device const uchar *W [[buffer(1)]],
                                          device const uchar *S [[buffer(2)]], device const uchar *B [[buffer(3)]],
                                          device float *C [[buffer(4)]], constant QuantMatParams &p [[buffer(5)]],
                                          uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 32];
    quant_nax_hybrid_128x64_impl<1>(A, W, S, B, C, p, W_tg, tgid, tid);
}
kernel void quant_nax_int8_g64_hyb_128x64(device half *A [[buffer(0)]], device const uchar *W [[buffer(1)]],
                                          device const uchar *S [[buffer(2)]], device const uchar *B [[buffer(3)]],
                                          device float *C [[buffer(4)]], constant QuantMatParams &p [[buffer(5)]],
                                          uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 32];
    quant_nax_hybrid_128x64_impl<2>(A, W, S, B, C, p, W_tg, tgid, tid);
}

// ============================================================================
// 5. METAL 4.1 HARDWARE NAX FUSED SwiGLU KERNELS (silu(A @ Wg^T) * (A @ Wu^T))
//    Zero software FP8/FP4 unpack, zero intermediate scratch buffer!
// ============================================================================

template <class T, int BM, int BN>
inline void quant_nax_swiglu_dense_impl(device T *A, device T *WG, device T *WU,
                                        device uchar *Y, constant QuantMatParams &p, uint2 tgid) {
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(p.M) - m0), n_rem = min(BN, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;
    int K = int(p.K), N = int(p.N);
    auto tA = tensor<device T, dextents<int, 2>, tensor_inline>(A + ulong(m0) * K, dextents<int, 2>(K, m_rem));
    auto tG = tensor<device T, dextents<int, 2>, tensor_inline>(WG + ulong(n0) * K, dextents<int, 2>(K, n_rem));
    auto tU = tensor<device T, dextents<int, 2>, tensor_inline>(WU + ulong(n0) * K, dextents<int, 2>(K, n_rem));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto cG = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
    auto cU = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
    op.run(tA, tG, cG);
    op.run(tA, tU, cU);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            int r = m0 + idx[1], col = n0 + idx[0];
            if (r < int(p.M) && col < N) {
                quant_store_y(Y, ulong(r) * N + col, quant_silu(cG[i]) * cU[i], p.out_f16);
            }
        }
    }
}

template <class WType, int WBits, int BM, int BN>
inline void quant_nax_swiglu_mx_impl(device half *A, device uchar *WG, device uchar *SG,
                                     device uchar *WU, device uchar *SU,
                                     device uchar *Y, constant QuantMatParams &p, uint2 tgid) {
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(p.M) - m0), n_rem = min(BN, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;
    int K = int(p.K), N = int(p.N);
    auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(A + ulong(m0) * K, dextents<int, 2>(K, m_rem));
    auto sg_sc = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(SG + ulong(n0) * (K >> 5));
    auto su_sc = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(SU + ulong(n0) * (K >> 5));
    using WPtr = typename tensor<device WType, dextents<int, 2>, tensor_inline,
                                 tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>::data_handle_type;
    ulong rb = (WBits == 4) ? (ulong(K) >> 1) : ulong(K);
    auto tG = tensor<device WType, dextents<int, 2>, tensor_inline,
                     tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        reinterpret_cast<WPtr>(WG + ulong(n0) * rb), dextents<int, 2>(K, n_rem), sg_sc);
    auto tU = tensor<device WType, dextents<int, 2>, tensor_inline,
                     tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        reinterpret_cast<WPtr>(WU + ulong(n0) * rb), dextents<int, 2>(K, n_rem), su_sc);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto cG = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
    auto cU = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
    op.run(tA, tG, cG);
    op.run(tA, tU, cU);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            int r = m0 + idx[1], col = n0 + idx[0];
            if (r < int(p.M) && col < N) {
                quant_store_y(Y, ulong(r) * N + col, quant_silu(cG[i]) * cU[i], p.out_f16);
            }
        }
    }
}

template <class WType, int BM, int BN>
inline void quant_nax_swiglu_row_impl(device half *A, device uchar *WG, device const float *SG,
                                      device uchar *WU, device const float *SU,
                                      device uchar *Y, constant QuantMatParams &p, uint2 tgid) {
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(p.M) - m0), n_rem = min(BN, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;
    int K = int(p.K), N = int(p.N);
    auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(A + ulong(m0) * K, dextents<int, 2>(K, m_rem));
    using WPtr = typename tensor<device WType, dextents<int, 2>, tensor_inline>::data_handle_type;
    auto tG = tensor<device WType, dextents<int, 2>, tensor_inline>(
        reinterpret_cast<WPtr>(WG + ulong(n0) * K), dextents<int, 2>(K, n_rem));
    auto tU = tensor<device WType, dextents<int, 2>, tensor_inline>(
        reinterpret_cast<WPtr>(WU + ulong(n0) * K), dextents<int, 2>(K, n_rem));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto cG = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
    auto cU = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
    op.run(tA, tG, cG);
    op.run(tA, tU, cU);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            int r = m0 + idx[1], col = n0 + idx[0];
            if (r < int(p.M) && col < N) {
                float gv = cG[i] * SG[col];
                float uv = cU[i] * SU[col];
                quant_store_y(Y, ulong(r) * N + col, quant_silu(gv) * uv, p.out_f16);
            }
        }
    }
}

#define DEF_NAX_SWIGLU_DENSE(NAME, T, BM, BN) \
kernel void NAME(device T *A [[buffer(0)]], device T *WG [[buffer(1)]], device uchar *SG [[buffer(2)]], \
                 device T *WU [[buffer(3)]], device uchar *SU [[buffer(4)]], device uchar *Y [[buffer(5)]], \
                 constant QuantMatParams &p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]]) { \
    (void)SG; (void)SU; \
    quant_nax_swiglu_dense_impl<T, BM, BN>(A, WG, WU, Y, p, tgid); \
}

#define DEF_NAX_SWIGLU_MX(NAME, WTYPE, WBITS, BM, BN) \
kernel void NAME(device half *A [[buffer(0)]], device uchar *WG [[buffer(1)]], device uchar *SG [[buffer(2)]], \
                 device uchar *WU [[buffer(3)]], device uchar *SU [[buffer(4)]], device uchar *Y [[buffer(5)]], \
                 constant QuantMatParams &p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]]) { \
    quant_nax_swiglu_mx_impl<WTYPE, WBITS, BM, BN>(A, WG, SG, WU, SU, Y, p, tgid); \
}

#define DEF_NAX_SWIGLU_ROW(NAME, WTYPE, BM, BN) \
kernel void NAME(device half *A [[buffer(0)]], device uchar *WG [[buffer(1)]], device const float *SG [[buffer(2)]], \
                 device uchar *WU [[buffer(3)]], device const float *SU [[buffer(4)]], device uchar *Y [[buffer(5)]], \
                 constant QuantMatParams &p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]]) { \
    quant_nax_swiglu_row_impl<WTYPE, BM, BN>(A, WG, SG, WU, SU, Y, p, tgid); \
}

DEF_NAX_SWIGLU_DENSE(quant_nax_swiglu_fp16_16x64,     half,                   16, 64)
DEF_NAX_SWIGLU_DENSE(quant_nax_swiglu_fp16_64x64,     half,                   64, 64)
DEF_NAX_SWIGLU_DENSE(quant_nax_swiglu_bf16_16x64,     bfloat,                 16, 64)
DEF_NAX_SWIGLU_DENSE(quant_nax_swiglu_bf16_64x64,     bfloat,                 64, 64)
DEF_NAX_SWIGLU_MX   (quant_nax_swiglu_mxfp4_16x64,    metal_fp4_e2m1_format, 4, 16, 64)
DEF_NAX_SWIGLU_MX   (quant_nax_swiglu_mxfp4_64x64,    metal_fp4_e2m1_format, 4, 64, 64)
DEF_NAX_SWIGLU_MX   (quant_nax_swiglu_mxint4_16x64,   int4b_format,          4, 16, 64)
DEF_NAX_SWIGLU_MX   (quant_nax_swiglu_mxint4_64x64,   int4b_format,          4, 64, 64)
DEF_NAX_SWIGLU_MX   (quant_nax_swiglu_mxfp8_16x64,    metal_fp8_e4m3_format, 8, 16, 64)
DEF_NAX_SWIGLU_MX   (quant_nax_swiglu_mxfp8_64x64,    metal_fp8_e4m3_format, 8, 64, 64)
DEF_NAX_SWIGLU_MX   (quant_nax_swiglu_mxint8_16x64,   int8_t,                8, 16, 64)
DEF_NAX_SWIGLU_MX   (quant_nax_swiglu_mxint8_64x64,   int8_t,                8, 64, 64)
DEF_NAX_SWIGLU_ROW  (quant_nax_swiglu_nvfp8_16x64,    metal_fp8_e4m3_format,    16, 64)
DEF_NAX_SWIGLU_ROW  (quant_nax_swiglu_nvfp8_64x64,    metal_fp8_e4m3_format,    64, 64)
DEF_NAX_SWIGLU_ROW  (quant_nax_swiglu_int8_row_16x64, int8_t,                   16, 64)
DEF_NAX_SWIGLU_ROW  (quant_nax_swiglu_int8_row_64x64, int8_t,                   64, 64)

// Split-K Parallel Gate+Up Hardware NAX (tgid.z in 0..2*splits-1):
// Runs gate and up across independent K-chunks concurrently (8x TGs at splits=4 -> 2x faster SwiGLU!).
template <class WType, int WBits>
inline void quant_nax_swiglu_mx_sk_impl(device half *A, device uchar *WG, device uchar *SG,
                                        device uchar *WU, device uchar *SU,
                                        device float *Part, constant QuantMatParams &p, uint3 tgid) {
    int m0 = int(tgid.y) * 16, n0 = int(tgid.x) * 64;
    int m_rem = min(16, int(p.M) - m0), n_rem = min(64, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;
    int K = int(p.K), N = int(p.N), sp = max(1, int(p.splits));
    bool is_up = int(tgid.z) >= sp;
    int sidx = is_up ? (int(tgid.z) - sp) : int(tgid.z);
    int kc = K / sp, k0 = sidx * kc;
    device uchar *W = is_up ? WU : WG;
    device uchar *WS = is_up ? SU : SG;
    auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
        A + ulong(m0) * K + k0, dextents<int, 2>(kc, m_rem), array<int, 2>{1, K});
    auto bs = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(
        WS + ulong(n0) * (K >> 5) + (k0 >> 5));
    using WPtr = typename tensor<device WType, dextents<int, 2>, tensor_inline,
                                 tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>::data_handle_type;
    ulong rb = (WBits == 4) ? (ulong(K) >> 1) : ulong(K);
    ulong k0b = (WBits == 4) ? (ulong(k0) >> 1) : ulong(k0);
    auto tB = tensor<device WType, dextents<int, 2>, tensor_inline,
                     tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        reinterpret_cast<WPtr>(W + ulong(n0) * rb + k0b), dextents<int, 2>(kc, n_rem), array<int, 2>{1, K}, bs);
    device float *dst = Part + ulong(tgid.z) * p.M * N;
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(
        dst + ulong(m0) * N + n0, dextents<int, 2>(n_rem, m_rem), array<int, 2>{1, N});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 64, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    op.run(tA, tB, tC);
}

template <class WType>
inline void quant_nax_swiglu_plain_sk_impl(device half *A, device uchar *WG, device uchar *WU,
                                           device float *Part, constant QuantMatParams &p, uint3 tgid,
                                           uint elem_bytes) {
    int m0 = int(tgid.y) * 16, n0 = int(tgid.x) * 64;
    int m_rem = min(16, int(p.M) - m0), n_rem = min(64, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;
    int K = int(p.K), N = int(p.N), sp = max(1, int(p.splits));
    bool is_up = int(tgid.z) >= sp;
    int sidx = is_up ? (int(tgid.z) - sp) : int(tgid.z);
    int kc = K / sp, k0 = sidx * kc;
    device uchar *W = is_up ? WU : WG;
    auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
        A + ulong(m0) * K + k0, dextents<int, 2>(kc, m_rem), array<int, 2>{1, K});
    using WPtr = typename tensor<device WType, dextents<int, 2>, tensor_inline>::data_handle_type;
    auto tB = tensor<device WType, dextents<int, 2>, tensor_inline>(
        reinterpret_cast<WPtr>(W + (ulong(n0) * K + k0) * elem_bytes), dextents<int, 2>(kc, n_rem), array<int, 2>{1, K});
    device float *dst = Part + ulong(tgid.z) * p.M * N;
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(
        dst + ulong(m0) * N + n0, dextents<int, 2>(n_rem, m_rem), array<int, 2>{1, N});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 64, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    op.run(tA, tB, tC);
}

#define DEF_NAX_SWIGLU_MX_SK(NAME, WTYPE, WBITS) \
kernel void NAME(device half *A [[buffer(0)]], device uchar *WG [[buffer(1)]], device uchar *SG [[buffer(2)]], \
                 device uchar *WU [[buffer(3)]], device uchar *SU [[buffer(4)]], device float *Part [[buffer(5)]], \
                 constant QuantMatParams &p [[buffer(6)]], uint3 tgid [[threadgroup_position_in_grid]]) { \
    quant_nax_swiglu_mx_sk_impl<WTYPE, WBITS>(A, WG, SG, WU, SU, Part, p, tgid); \
}

#define DEF_NAX_SWIGLU_PLAIN_SK(NAME, WTYPE, EBYTES) \
kernel void NAME(device half *A [[buffer(0)]], device uchar *WG [[buffer(1)]], device uchar *SG [[buffer(2)]], \
                 device uchar *WU [[buffer(3)]], device uchar *SU [[buffer(4)]], device float *Part [[buffer(5)]], \
                 constant QuantMatParams &p [[buffer(6)]], uint3 tgid [[threadgroup_position_in_grid]]) { \
    (void)SG; (void)SU; \
    quant_nax_swiglu_plain_sk_impl<WTYPE>(A, WG, WU, Part, p, tgid, EBYTES); \
}

DEF_NAX_SWIGLU_MX_SK   (quant_nax_swiglu_mxfp4_sk_16x64,    metal_fp4_e2m1_format, 4)
DEF_NAX_SWIGLU_MX_SK   (quant_nax_swiglu_mxint4_sk_16x64,   int4b_format,          4)
DEF_NAX_SWIGLU_MX_SK   (quant_nax_swiglu_mxfp8_sk_16x64,    metal_fp8_e4m3_format, 8)
DEF_NAX_SWIGLU_MX_SK   (quant_nax_swiglu_mxint8_sk_16x64,   int8_t,                8)
DEF_NAX_SWIGLU_PLAIN_SK(quant_nax_swiglu_fp16_sk_16x64,     half,                  2)
DEF_NAX_SWIGLU_PLAIN_SK(quant_nax_swiglu_nvfp8_sk_16x64,    metal_fp8_e4m3_format, 1)
DEF_NAX_SWIGLU_PLAIN_SK(quant_nax_swiglu_int8_row_sk_16x64, int8_t,                1)
#endif
