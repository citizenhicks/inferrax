// Model-agnostic quantized linear & SwiGLU Metal 4.1 host bridge.
// Included from native/linear.m so all models (DFlash2, Qwen4, Qwen3.5, Mistral5,
// and standalone emlx::quant::QuantEngine) share one Metal device, queue, library,
// lazy PSO cache, and wait accounting.

typedef enum {
    QuantFmtFp16       = 0,
    QuantFmtBf16       = 1,
    QuantFmtInt8Affine = 2,
    QuantFmtInt8Row    = 3,
    QuantFmtMxInt8     = 4,
    QuantFmtInt4Affine = 5,
    QuantFmtMxInt4     = 6,
    QuantFmtMxFp8      = 7,
    QuantFmtMxFp4      = 8,
    QuantFmtNvFp8      = 9,
    QuantFmtNvFp4      = 10,
    QuantFmtInt4Row    = 11,
} QuantFormatCode;

typedef enum {
    ActQuantOff   = 0,
    ActQuantAuto  = 1,
    ActQuantInt8  = 2,
    ActQuantFp8   = 3,
    ActQuantMxFp4 = 4,
} ActQuantCode;

typedef struct {
    uint32_t count;
    float scale;
    uint64_t stop_addr;
} QuantActPostParams;

typedef struct {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t x_f16;
    uint32_t out_f16;
    uint32_t splits;
    float tensor_scale;
    float tensor_scale_b;
    uint64_t stop_addr;
    float clamp_scale;
    uint32_t pad0;
} QuantMatParams;

static inline size_t quant_align256(size_t n) {
    return (n + 255u) & ~(size_t)255u;
}

static inline bool quant_layout_offsets(uint32_t fmt, uint32_t rows, uint32_t cols,
                                        size_t *scales_off, size_t *biases_off, size_t *total_bytes) {
    size_t r = rows, c = cols;
    size_t data_bytes = 0, sc_bytes = 0, bi_bytes = 0;
    switch (fmt) {
        case QuantFmtFp16:
        case QuantFmtBf16:
            data_bytes = r * c * 2;
            break;
        case QuantFmtInt8Affine:
            if (c % 64 != 0) return false;
            data_bytes = r * c;
            sc_bytes = r * (c / 64) * 2;
            bi_bytes = sc_bytes;
            break;
        case QuantFmtInt8Row:
        case QuantFmtNvFp8:
            if (c % 16 != 0) return false;
            data_bytes = r * c;
            sc_bytes = r * 4;
            break;
        case QuantFmtMxInt8:
        case QuantFmtMxFp8:
            if (c % 32 != 0) return false;
            data_bytes = r * c;
            sc_bytes = r * (c / 32);
            break;
        case QuantFmtInt4Affine:
            if (c % 64 != 0) return false;
            data_bytes = r * (c / 2);
            sc_bytes = r * (c / 64) * 2;
            bi_bytes = sc_bytes;
            break;
        case QuantFmtMxInt4:
        case QuantFmtMxFp4:
            if (c % 32 != 0) return false;
            data_bytes = r * (c / 2);
            sc_bytes = r * (c / 32);
            break;
        case QuantFmtNvFp4:
            if (c % 32 != 0) return false;
            data_bytes = r * (c / 2);
            sc_bytes = r * (c / 16);
            break;
        case QuantFmtInt4Row:
            if (c % 32 != 0) return false;
            data_bytes = r * (c / 2);
            sc_bytes = r * 4;
            break;
        default:
            return false;
    }
    size_t s_off = quant_align256(data_bytes);
    size_t b_off = s_off + (sc_bytes ? quant_align256(sc_bytes) : 0);
    size_t tot = b_off + (bi_bytes ? quant_align256(bi_bytes) : 0);
    if (scales_off) *scales_off = s_off;
    if (biases_off) *biases_off = b_off;
    if (total_bytes) *total_bytes = tot;
    return true;
}

static id<MTLComputePipelineState> quant_get_pso_ex(EmlxLinear *linear, NSString *name,
                                                    uint32_t m_tile, bool x_f16, int k_tail256) {
    NSString *key = name;
    if (m_tile) {
        if (k_tail256 >= 0) {
            key = [NSString stringWithFormat:@"%@#%u#%u#%d", name, m_tile, x_f16 ? 1u : 0u, k_tail256];
        } else {
            key = [NSString stringWithFormat:@"%@#%u#%u", name, m_tile, x_f16 ? 1u : 0u];
        }
    }
    @synchronized(linear->quant_psos) {
        id<MTLComputePipelineState> cached = linear->quant_psos[key];
        if (cached) return cached;
        id<MTLFunction> fn = nil;
        if (m_tile) {
            MTLFunctionConstantValues *vals = [MTLFunctionConstantValues new];
            [vals setConstantValue:&m_tile type:MTLDataTypeUInt atIndex:2];
            [vals setConstantValue:&x_f16 type:MTLDataTypeBool atIndex:3];
            if (k_tail256 >= 0) {
                bool tail = (k_tail256 != 0);
                [vals setConstantValue:&tail type:MTLDataTypeBool atIndex:4];
            }
            fn = [linear->library newFunctionWithName:name constantValues:vals error:nil];
        } else {
            fn = [linear->library newFunctionWithName:name];
        }
        if (!fn) return nil;
        id<MTLComputePipelineState> pso = [linear->queue.device newComputePipelineStateWithFunction:fn error:nil];
        if (pso) linear->quant_psos[key] = pso;
        return pso;
    }
}

static id<MTLComputePipelineState> quant_get_pso(EmlxLinear *linear, NSString *name,
                                                 uint32_t m_tile, bool x_f16) {
    return quant_get_pso_ex(linear, name, m_tile, x_f16, -1);
}

static void quant_prewarm(EmlxLinear *linear, uint32_t fmt) {
    NSString *simt = nil, *simt_q512 = nil, *simt_k4 = nil, *multi = nil, *nax = nil, *swig = nil, *swig_sk = nil, *swig_simt = nil;
    switch (fmt) {
        case QuantFmtFp16:       simt = @"quant_simt_fp16";     simt_q512 = @"quant_simt_q512_fp16";     simt_k4 = @"quant_simt_k4_fp16";     multi = @"quant_simt_multi_fp16";     nax = @"quant_nax_fp16_16x64";        swig = @"quant_nax_swiglu_fp16_16x64";     swig_sk = @"quant_nax_swiglu_fp16_sk_16x64";     swig_simt = @"quant_swiglu_fp16";     break;
        case QuantFmtBf16:       simt = @"quant_simt_bf16";     simt_q512 = @"quant_simt_q512_bf16";     simt_k4 = @"quant_simt_k4_bf16";     multi = @"quant_simt_multi_bf16";     nax = @"quant_nax_bf16_16x64";        swig_simt = @"quant_swiglu_bf16";          break;
        case QuantFmtInt8Affine: simt = @"quant_simt_int8_g64"; simt_q512 = @"quant_simt_q512_int8_g64"; simt_k4 = @"quant_simt_k4_int8_g64"; multi = @"quant_simt_multi_int8_g64"; nax = @"quant_nax_int8_g64_hyb_16x64"; break;
        case QuantFmtInt8Row:    simt = @"quant_simt_int8_row"; simt_q512 = @"quant_simt_q512_int8_row"; simt_k4 = @"quant_simt_k4_int8_row"; multi = @"quant_simt_multi_int8_row"; nax = @"quant_nax_int8_row_16x64";    swig = @"quant_nax_swiglu_int8_row_16x64"; swig_sk = @"quant_nax_swiglu_int8_row_sk_16x64"; swig_simt = @"quant_swiglu_int8_row"; break;
        case QuantFmtMxInt8:     simt = @"quant_simt_mxint8";   simt_q512 = @"quant_simt_q512_mxint8";   simt_k4 = @"quant_simt_k4_mxint8";   multi = @"quant_simt_multi_mxint8";   nax = @"quant_nax_mxint8_16x64";      swig = @"quant_nax_swiglu_mxint8_16x64";   swig_sk = @"quant_nax_swiglu_mxint8_sk_16x64";   swig_simt = @"quant_swiglu_mxint8";   break;
        case QuantFmtInt4Affine: simt = @"quant_simt_int4_g64"; simt_q512 = @"quant_simt_q512_int4_g64"; simt_k4 = @"quant_simt_k4_int4_g64"; multi = @"quant_simt_multi_int4_g64"; nax = @"quant_nax_int4_g64_hyb_16x64"; break;
        case QuantFmtMxInt4:     simt = @"quant_simt_mxint4";   simt_q512 = @"quant_simt_q512_mxint4";   simt_k4 = @"quant_simt_k4_mxint4";   multi = @"quant_simt_multi_mxint4";   nax = @"quant_nax_mxint4_16x64";      swig = @"quant_nax_swiglu_mxint4_16x64";   swig_sk = @"quant_nax_swiglu_mxint4_sk_16x64";   swig_simt = @"quant_swiglu_mxint4";   break;
        case QuantFmtMxFp8:      simt = @"quant_simt_mxfp8";    simt_q512 = @"quant_simt_q512_mxfp8";    simt_k4 = @"quant_simt_k4_mxfp8";    multi = @"quant_simt_multi_mxfp8";    nax = @"quant_nax_mxfp8_16x64";       swig = @"quant_nax_swiglu_mxfp8_16x64";    swig_sk = @"quant_nax_swiglu_mxfp8_sk_16x64";    swig_simt = @"quant_swiglu_mxfp8";    break;
        case QuantFmtMxFp4:      simt = @"quant_simt_mxfp4";    simt_q512 = @"quant_simt_q512_mxfp4";    simt_k4 = @"quant_simt_k4_mxfp4";    multi = @"quant_simt_multi_mxfp4";    nax = @"quant_nax_mxfp4_16x64";       swig = @"quant_nax_swiglu_mxfp4_16x64";    swig_sk = @"quant_nax_swiglu_mxfp4_sk_16x64";    swig_simt = @"quant_swiglu_mxfp4";    break;
        case QuantFmtNvFp8:      simt = @"quant_simt_nvfp8";    simt_q512 = @"quant_simt_q512_nvfp8";    simt_k4 = @"quant_simt_k4_nvfp8";    multi = @"quant_simt_multi_nvfp8";    nax = @"quant_nax_nvfp8_16x64";       swig = @"quant_nax_swiglu_nvfp8_16x64";    swig_sk = @"quant_nax_swiglu_nvfp8_sk_16x64";    swig_simt = @"quant_swiglu_nvfp8";    break;
        case QuantFmtNvFp4:      simt = @"quant_simt_nvfp4";    simt_q512 = @"quant_simt_q512_nvfp4";    simt_k4 = @"quant_simt_k4_nvfp4";    multi = @"quant_simt_multi_nvfp4";    nax = @"quant_nax_nvfp4_hyb_16x64";   swig_simt = @"quant_swiglu_nvfp4";         break;
        case QuantFmtInt4Row:    simt = @"quant_simt_int4_row"; simt_q512 = @"quant_simt_q512_int4_row"; simt_k4 = @"quant_simt_k4_int4_row"; multi = @"quant_simt_multi_int4_row"; nax = @"quant_nax_int4_row_16x64";    swig_simt = @"quant_swiglu_int4_row";      break;
        default: break;
    }
    (void)quant_get_pso(linear, @"quant_cast_f32_to_f16", 0, false);
    (void)quant_get_pso(linear, @"quant_reduce_splitk", 0, false);
    (void)quant_get_pso(linear, @"quant_reduce_splitk_row", 0, false);
    (void)quant_get_pso(linear, @"quant_reduce_swiglu", 0, false);
    (void)quant_get_pso(linear, @"quant_reduce_swiglu_row", 0, false);
    if (nax) (void)quant_get_pso(linear, nax, 0, false);
    if (swig) (void)quant_get_pso(linear, swig, 0, false);
    if (swig_sk) (void)quant_get_pso(linear, swig_sk, 0, false);
    for (uint32_t m = 1; m <= 8; ++m) {
        if (simt) {
            (void)quant_get_pso(linear, simt, m, false);
            (void)quant_get_pso(linear, simt, m, true);
        }
        if (simt_q512 && m <= 4) {
            (void)quant_get_pso_ex(linear, simt_q512, m, false, 0);
            (void)quant_get_pso_ex(linear, simt_q512, m, true, 0);
        }
        if (simt_k4) {
            (void)quant_get_pso(linear, simt_k4, m, false);
            (void)quant_get_pso(linear, simt_k4, m, true);
        }
        if (multi) {
            (void)quant_get_pso(linear, multi, m, false);
            (void)quant_get_pso(linear, multi, m, true);
        }
        if (swig_simt) (void)quant_get_pso(linear, swig_simt, m, true);
    }
}

static inline uint32_t quant_nax_k_align(uint32_t fmt) {
    switch (fmt) {
        case QuantFmtFp16:
        case QuantFmtBf16:
        case QuantFmtNvFp4:
        case QuantFmtInt4Affine:
        case QuantFmtInt8Affine:
            return 64u;
        case QuantFmtInt8Row:
        case QuantFmtNvFp8:
        case QuantFmtMxInt8:
        case QuantFmtMxFp8:
            return 128u;
        case QuantFmtMxInt4:
        case QuantFmtMxFp4:
        case QuantFmtInt4Row:
            return 256u;
        default:
            return 0u;
    }
}

static inline bool quant_nax_supported_shape(EmlxLinear *linear, uint32_t fmt, uint32_t rows, uint32_t cols) {
    uint32_t ka = quant_nax_k_align(fmt);
    return linear->has_metal41 && rows >= 16u && ka != 0u && cols >= ka && (cols % ka == 0u);
}

// Pick Split-K factor for small-M NAX so total TGs saturate all 40 Apple Silicon cores.
static inline uint32_t quant_choose_splits(uint32_t fmt, uint32_t rows, uint32_t cols, uint32_t inputs,
                                           uint32_t BM, uint32_t BN, size_t avail_part_bytes) {
    if (BM != 16u || inputs > 32u || cols < 1024u) return 1u;
    uint32_t base_tgs = ((rows + BN - 1u) / BN) * ((inputs + BM - 1u) / BM);
    if (base_tgs >= 96u) return 1u;
    uint32_t ka = quant_nax_k_align(fmt);
    size_t one_plane = (size_t)inputs * rows * sizeof(float);
    if (one_plane == 0 || avail_part_bytes < 2u * one_plane) return 1u;
    // Target >= 256 TGs (6.4 TGs/core on M5 Max) while keeping each K-chunk aligned & >= 512.
    uint32_t target = (256u + base_tgs - 1u) / base_tgs;
    if (target > 8u) target = 8u;
    uint32_t best = 1u;
    for (uint32_t sp = 2u; sp <= target; ++sp) {
        if ((size_t)sp * one_plane <= avail_part_bytes &&
            (cols % sp == 0u) && ((cols / sp) % ka == 0u) && (cols / sp) >= 512u) {
            best = sp;
        }
    }
    return best;
}

// Encodes Y[M, N] = X[M, K] @ W[N, K]^T into an active compute encoder.
// force_mode: 0 = auto M-regime SIMT/NAX dispatch, 1 = force SIMT, 2 = force NAX.
// stop_addr: optional GPU virtual address of a uint32 stop flag (0 = disabled).
// clamp_scale: optional fused Mistral 5 clamped squared ReLU (0.0f = disabled).
static bool encode_quant_matmul_ex(EmlxLinear *linear, id<MTLComputeCommandEncoder> enc,
                                   uint32_t fmt, uint32_t x_f16, uint32_t out_f16,
                                   id<MTLBuffer> x_buf, size_t x_off,
                                   id<MTLBuffer> w_buf, size_t w_off,
                                   id<MTLBuffer> y_buf, size_t y_off,
                                   uint32_t cols, uint32_t rows, uint32_t inputs,
                                   float tensor_scale,
                                   id<MTLBuffer> work_buf, size_t work_off, size_t work_bytes,
                                   uint32_t force_mode, uint64_t stop_addr, float clamp_scale) {
    size_t sc_rel = 0, bi_rel = 0;
    if (!inputs || !rows || !cols || !quant_layout_offsets(fmt, rows, cols, &sc_rel, &bi_rel, NULL)) {
        return false;
    }
    size_t sc_off = w_off + sc_rel;
    size_t bi_off = w_off + bi_rel;

    // Measured Apple M5 Max dispatch policy:
    //  - M = 1..4 decode: 4-row/SIMD 16-elem/lane quant_simt_q512 saturates 480-540 GB/s
    //    across ALL formats (including NVFP4, MXFP4, Int4Row, Int8Row, NVFP8, MXFP8)!
    //  - Narrow matrices (rows <= 1024, K % 1024 == 0): 4-SIMD/row quant_simt_k4 beats NAX Split-K
    //    with zero partial writes and zero inter-kernel barriers.
    //  - M >= 4..8: Metal 4.1 NAX (with Split-K on small N, BM=128 hybrid for NVFP4/g64 at M>=128,
    //    120-TOPS INT8xINT8->INT32 and 90-TOPS INT8xINT4->INT32 at M>=64).
    bool is_hybrid = (fmt == QuantFmtNvFp4 || fmt == QuantFmtInt4Affine || fmt == QuantFmtInt8Affine);
    bool is_fp8 = (fmt == QuantFmtMxFp8 || fmt == QuantFmtNvFp8);
    uint32_t nax_min_m = 8u;
    uint32_t nax_min_rows = is_fp8 ? 512u : 1024u;
    bool simt_wide_k_win = !is_fp8 && cols >= 8192u && rows <= 2048u && inputs <= 6u;
    bool want_nax = (force_mode == 2) ||
                    (force_mode == 0 && linear->has_native_nax && !out_f16 && !simt_wide_k_win && rows >= nax_min_rows && inputs >= nax_min_m);
    if (want_nax && !out_f16 && stop_addr == 0u && clamp_scale == 0.0f &&
        quant_nax_supported_shape(linear, fmt, rows, cols)) {
        uint32_t aq = linear->act_quant;
        // 1a) 120-TOPS INT8xINT8->INT32 (Int8Row) & 90-TOPS INT8xINT4->INT32 (Int4Row) W*A8 NAX
        bool want_int8_act = ((fmt == QuantFmtInt8Row || fmt == QuantFmtInt4Row) &&
                              work_buf &&
                              ((aq == ActQuantAuto && inputs >= 64u) ||
                               (aq == ActQuantInt8 && inputs >= 16u)));
        if (want_int8_act) {
            size_t aq_bytes = quant_align256((size_t)inputs * cols);
            size_t as_bytes = quant_align256((size_t)inputs * sizeof(float));
            if (work_bytes >= aq_bytes + as_bytes) {
                id<MTLComputePipelineState> p_qa = quant_get_pso(linear, @"quant_act_int8_row", 0, false);
                uint32_t BM_i8 = (inputs >= 512u) ? 128u : 64u;
                NSString *mm_name = (fmt == QuantFmtInt4Row)
                    ? (BM_i8 == 128u ? @"quant_nax_int8_int4_i32_128x64" : @"quant_nax_int8_int4_i32_64x64")
                    : (BM_i8 == 128u ? @"quant_nax_int8_i32_128x64" : @"quant_nax_int8_i32_64x64");
                id<MTLComputePipelineState> p_mm = quant_get_pso(linear, mm_name, 0, false);
                if (p_qa && p_mm) {
                    if (enc.dispatchType != MTLDispatchTypeSerial) {
                        id<MTLResource> wr = work_buf;
                        [enc memoryBarrierWithResources:&wr count:1];
                    }
                    QuantMatParams p = {inputs, rows, cols, x_f16, 0u, 1u, tensor_scale, 1.0f, 0u, 0.0f, 0u};
                    [enc setComputePipelineState:p_qa];
                    [enc setBuffer:x_buf offset:x_off atIndex:0];
                    [enc setBuffer:work_buf offset:work_off atIndex:1];
                    [enc setBuffer:work_buf offset:work_off + aq_bytes atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(inputs, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    if (enc.dispatchType != MTLDispatchTypeSerial) {
                        id<MTLResource> wr = work_buf;
                        [enc memoryBarrierWithResources:&wr count:1];
                    }

                    [enc setComputePipelineState:p_mm];
                    [enc setBuffer:work_buf offset:work_off atIndex:0];
                    [enc setBuffer:work_buf offset:work_off + aq_bytes atIndex:1];
                    [enc setBuffer:w_buf offset:w_off atIndex:2];
                    [enc setBuffer:w_buf offset:sc_off atIndex:3];
                    [enc setBuffer:y_buf offset:y_off atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((rows + 63u) / 64u, (inputs + BM_i8 - 1u) / BM_i8, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    return true;
                }
            }
        }
        // 1b) Dynamic FP8xFP8 (NvFp8) / MXFP8xMXFP8 (MxFp8) W8A8 NAX when --act-quant fp8
        if (aq == ActQuantFp8 && inputs >= 16u && work_buf && (fmt == QuantFmtNvFp8 || fmt == QuantFmtMxFp8)) {
            size_t aq_bytes = quant_align256((size_t)inputs * cols);
            size_t as_bytes = quant_align256(fmt == QuantFmtNvFp8 ? (size_t)inputs * sizeof(float)
                                                                  : (size_t)inputs * (cols >> 5));
            if (work_bytes >= aq_bytes + as_bytes) {
                id<MTLComputePipelineState> p_qa = quant_get_pso(
                    linear, fmt == QuantFmtNvFp8 ? @"quant_act_fp8_row" : @"quant_act_mxfp8", 0, false);
                id<MTLComputePipelineState> p_mm = quant_get_pso(
                    linear, fmt == QuantFmtNvFp8 ? @"quant_nax_fp8_fp8_64x64" : @"quant_nax_mxfp8_mxfp8_64x64", 0, false);
                if (p_qa && p_mm) {
                    if (enc.dispatchType != MTLDispatchTypeSerial) {
                        id<MTLResource> wr = work_buf;
                        [enc memoryBarrierWithResources:&wr count:1];
                    }
                    QuantMatParams p = {inputs, rows, cols, x_f16, 0u, 1u, tensor_scale, 1.0f, 0u, 0.0f, 0u};
                    [enc setComputePipelineState:p_qa];
                    [enc setBuffer:x_buf offset:x_off atIndex:0];
                    [enc setBuffer:work_buf offset:work_off atIndex:1];
                    [enc setBuffer:work_buf offset:work_off + aq_bytes atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    if (fmt == QuantFmtNvFp8) {
                        [enc dispatchThreadgroups:MTLSizeMake(inputs, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        [enc dispatchThreadgroups:MTLSizeMake(cols >> 5, inputs, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    if (enc.dispatchType != MTLDispatchTypeSerial) {
                        id<MTLResource> wr = work_buf;
                        [enc memoryBarrierWithResources:&wr count:1];
                    }
                    [enc setComputePipelineState:p_mm];
                    [enc setBuffer:work_buf offset:work_off atIndex:0];
                    [enc setBuffer:work_buf offset:work_off + aq_bytes atIndex:1];
                    [enc setBuffer:w_buf offset:w_off atIndex:2];
                    [enc setBuffer:w_buf offset:sc_off atIndex:3];
                    [enc setBuffer:y_buf offset:y_off atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((rows + 63u) / 64u, (inputs + 63u) / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    return true;
                }
            }
        }
        // 1c) Dynamic MXFP4xMXFP4 W4A4 NAX when --act-quant mxfp4
        if (aq == ActQuantMxFp4 && inputs >= 16u && work_buf && fmt == QuantFmtMxFp4) {
            size_t aq_bytes = quant_align256((size_t)inputs * (cols >> 1));
            size_t as_bytes = quant_align256((size_t)inputs * (cols >> 5));
            if (work_bytes >= aq_bytes + as_bytes) {
                id<MTLComputePipelineState> p_qa = quant_get_pso(linear, @"quant_act_mxfp4", 0, false);
                id<MTLComputePipelineState> p_mm = quant_get_pso(linear, @"quant_nax_mxfp4_mxfp4_64x64", 0, false);
                if (p_qa && p_mm) {
                    if (enc.dispatchType != MTLDispatchTypeSerial) {
                        id<MTLResource> wr = work_buf;
                        [enc memoryBarrierWithResources:&wr count:1];
                    }
                    QuantMatParams p = {inputs, rows, cols, x_f16, 0u, 1u, tensor_scale, 1.0f, 0u, 0.0f, 0u};
                    [enc setComputePipelineState:p_qa];
                    [enc setBuffer:x_buf offset:x_off atIndex:0];
                    [enc setBuffer:work_buf offset:work_off atIndex:1];
                    [enc setBuffer:work_buf offset:work_off + aq_bytes atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(cols >> 5, inputs, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    if (enc.dispatchType != MTLDispatchTypeSerial) {
                        id<MTLResource> wr = work_buf;
                        [enc memoryBarrierWithResources:&wr count:1];
                    }
                    [enc setComputePipelineState:p_mm];
                    [enc setBuffer:work_buf offset:work_off atIndex:0];
                    [enc setBuffer:work_buf offset:work_off + aq_bytes atIndex:1];
                    [enc setBuffer:w_buf offset:w_off atIndex:2];
                    [enc setBuffer:w_buf offset:sc_off atIndex:3];
                    [enc setBuffer:y_buf offset:y_off atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((rows + 63u) / 64u, (inputs + 63u) / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    return true;
                }
            }
        }

        // 2) Standard W*A16 NAX path (needs half A, or bfloat A for BF16) + automatic Split-K
        id<MTLBuffer> a_buf = x_buf;
        size_t a_off = x_off;
        size_t used_work = 0;
        bool need_cast = (fmt == QuantFmtBf16) || !x_f16;
        if (need_cast) {
            size_t cast_bytes = quant_align256((size_t)inputs * cols * 2u);
            if (!work_buf || work_bytes < cast_bytes) {
                goto simt_fallback;
            }
            NSString *cast_name = (fmt == QuantFmtBf16)
                ? (x_f16 ? @"quant_cast_f16_to_bf16" : @"quant_cast_f32_to_bf16")
                : @"quant_cast_f32_to_f16";
            id<MTLComputePipelineState> p_cast = quant_get_pso(linear, cast_name, 0, false);
            if (!p_cast) goto simt_fallback;
            if (enc.dispatchType != MTLDispatchTypeSerial) {
                id<MTLResource> wr = work_buf;
                [enc memoryBarrierWithResources:&wr count:1];
            }
            uint32_t count = inputs * cols;
            [enc setComputePipelineState:p_cast];
            [enc setBuffer:x_buf offset:x_off atIndex:0];
            [enc setBuffer:work_buf offset:work_off atIndex:1];
            [enc setBytes:&count length:sizeof(count) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (enc.dispatchType != MTLDispatchTypeSerial) {
                id<MTLResource> wr = work_buf;
                [enc memoryBarrierWithResources:&wr count:1];
            }
            a_buf = work_buf;
            a_off = work_off;
            used_work = cast_bytes;
        }

        uint32_t BM = (is_hybrid && inputs >= 128u) ? 128u : ((inputs >= 64u) ? 64u : 16u);
        uint32_t BN = 64u;
        size_t part_off = work_off + used_work;
        size_t avail_part = (work_buf && work_bytes > used_work) ? (work_bytes - used_work) : 0;
        uint32_t splits = quant_choose_splits(fmt, rows, cols, inputs, BM, BN, avail_part);
        // If even with Split-K we have too few TGs (< 32) on auto mode, prefer high-occupancy SIMT.
        uint32_t total_tgs = ((rows + BN - 1u) / BN) * ((inputs + BM - 1u) / BM) * splits;
        if (force_mode == 0 && total_tgs < 32u) {
            goto simt_fallback;
        }

        NSString *kname = nil;
        switch (fmt) {
            case QuantFmtFp16:       kname = BM == 64 ? @"quant_nax_fp16_64x64"        : @"quant_nax_fp16_16x64"; break;
            case QuantFmtBf16:       kname = BM == 64 ? @"quant_nax_bf16_64x64"        : @"quant_nax_bf16_16x64"; break;
            case QuantFmtInt8Row:    kname = BM == 64 ? @"quant_nax_int8_row_64x64"    : @"quant_nax_int8_row_16x64"; break;
            case QuantFmtMxInt8:     kname = BM == 64 ? @"quant_nax_mxint8_64x64"      : @"quant_nax_mxint8_16x64"; break;
            case QuantFmtMxInt4:     kname = BM == 64 ? @"quant_nax_mxint4_64x64"      : @"quant_nax_mxint4_16x64"; break;
            case QuantFmtMxFp8:      kname = BM == 64 ? @"quant_nax_mxfp8_64x64"       : @"quant_nax_mxfp8_16x64"; break;
            case QuantFmtMxFp4:      kname = BM == 64 ? @"quant_nax_mxfp4_64x64"       : @"quant_nax_mxfp4_16x64"; break;
            case QuantFmtNvFp8:      kname = BM == 64 ? @"quant_nax_nvfp8_64x64"       : @"quant_nax_nvfp8_16x64"; break;
            case QuantFmtNvFp4:      kname = BM == 128 ? @"quant_nax_nvfp4_hyb_128x64"   : (BM == 64 ? @"quant_nax_nvfp4_hyb_64x64"    : @"quant_nax_nvfp4_hyb_16x64"); break;
            case QuantFmtInt4Row:    kname = BM == 64 ? @"quant_nax_int4_row_64x64"    : @"quant_nax_int4_row_16x64"; break;
            case QuantFmtInt4Affine: kname = BM == 128 ? @"quant_nax_int4_g64_hyb_128x64": (BM == 64 ? @"quant_nax_int4_g64_hyb_64x64" : @"quant_nax_int4_g64_hyb_16x64"); break;
            case QuantFmtInt8Affine: kname = BM == 128 ? @"quant_nax_int8_g64_hyb_128x64": (BM == 64 ? @"quant_nax_int8_g64_hyb_64x64" : @"quant_nax_int8_g64_hyb_16x64"); break;
            default: break;
        }
        id<MTLComputePipelineState> p_nax = kname ? quant_get_pso(linear, kname, 0, false) : nil;
        if (p_nax) {
            if (splits > 1u && !need_cast && enc.dispatchType != MTLDispatchTypeSerial) {
                id<MTLResource> wr = work_buf;
                [enc memoryBarrierWithResources:&wr count:1];
            }
            id<MTLBuffer> dst_buf = (splits > 1u) ? work_buf : y_buf;
            size_t dst_off = (splits > 1u) ? part_off : y_off;
            QuantMatParams p = {inputs, rows, cols, 1u, out_f16, splits, tensor_scale, 1.0f, 0u, 0.0f, 0u};
            [enc setComputePipelineState:p_nax];
            [enc setBuffer:a_buf offset:a_off atIndex:0];
            [enc setBuffer:w_buf offset:w_off atIndex:1];
            if (fmt == QuantFmtFp16 || fmt == QuantFmtBf16) {
                [enc setBuffer:dst_buf offset:dst_off atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
            } else if (fmt == QuantFmtInt4Affine || fmt == QuantFmtInt8Affine) {
                [enc setBuffer:w_buf offset:sc_off atIndex:2];
                [enc setBuffer:w_buf offset:bi_off atIndex:3];
                [enc setBuffer:dst_buf offset:dst_off atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
            } else {
                [enc setBuffer:w_buf offset:sc_off atIndex:2];
                [enc setBuffer:dst_buf offset:dst_off atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
            }
            [enc dispatchThreadgroups:MTLSizeMake((rows + BN - 1u) / BN, (inputs + BM - 1u) / BM, splits)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            if (splits > 1u) {
                if (enc.dispatchType != MTLDispatchTypeSerial) {
                    id<MTLResource> wr = work_buf;
                    [enc memoryBarrierWithResources:&wr count:1];
                }
                bool row_scaled = (fmt == QuantFmtInt8Row || fmt == QuantFmtNvFp8 || fmt == QuantFmtInt4Row);
                id<MTLComputePipelineState> p_red = quant_get_pso(
                    linear, row_scaled ? @"quant_reduce_splitk_row" : @"quant_reduce_splitk", 0, false);
                if (!p_red) return false;
                uint32_t total = inputs * rows;
                [enc setComputePipelineState:p_red];
                [enc setBuffer:work_buf offset:part_off atIndex:0];
                if (row_scaled) {
                    [enc setBuffer:w_buf offset:sc_off atIndex:1];
                    [enc setBuffer:y_buf offset:y_off atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                } else {
                    [enc setBuffer:y_buf offset:y_off atIndex:1];
                    [enc setBytes:&p length:sizeof(p) atIndex:2];
                }
                [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            return true;
        }
    }

    // Portable Metal 3+ simdgroup_matrix (64x64x64 / 32x64x64) tiled GEMM for M >= 24 on Apple
    // M1-M4 (where Metal 4.1 NAX is software-emulated) and whenever stop_addr != 0 or clamp_scale != 0.
    uint32_t sgmm_bm = (inputs > 32u && rows > 4096u) ? 64u : 32u;
    uint32_t sgmm_tgs = ((rows + 63u) / 64u) * ((inputs + sgmm_bm - 1u) / sgmm_bm);
    if (force_mode == 0 && inputs >= 24u && rows >= 256u && sgmm_tgs >= 24u && (cols % 64u) == 0u) {
        NSString *sgmm_name = nil;
        bool bm64 = (sgmm_bm == 64u);
        switch (fmt) {
            case QuantFmtFp16:       sgmm_name = bm64 ? @"quant_sgmm_64x64_fp16"     : @"quant_sgmm_32x64_fp16"; break;
            case QuantFmtBf16:       sgmm_name = bm64 ? @"quant_sgmm_64x64_bf16"     : @"quant_sgmm_32x64_bf16"; break;
            case QuantFmtInt8Affine: sgmm_name = bm64 ? @"quant_sgmm_64x64_int8_g64" : @"quant_sgmm_32x64_int8_g64"; break;
            case QuantFmtInt8Row:    sgmm_name = bm64 ? @"quant_sgmm_64x64_int8_row" : @"quant_sgmm_32x64_int8_row"; break;
            case QuantFmtMxInt8:     sgmm_name = bm64 ? @"quant_sgmm_64x64_mxint8"   : @"quant_sgmm_32x64_mxint8"; break;
            case QuantFmtInt4Affine: sgmm_name = bm64 ? @"quant_sgmm_64x64_int4_g64" : @"quant_sgmm_32x64_int4_g64"; break;
            case QuantFmtMxInt4:     sgmm_name = bm64 ? @"quant_sgmm_64x64_mxint4"   : @"quant_sgmm_32x64_mxint4"; break;
            case QuantFmtMxFp8:      sgmm_name = bm64 ? @"quant_sgmm_64x64_mxfp8"    : @"quant_sgmm_32x64_mxfp8"; break;
            case QuantFmtMxFp4:      sgmm_name = bm64 ? @"quant_sgmm_64x64_mxfp4"    : @"quant_sgmm_32x64_mxfp4"; break;
            case QuantFmtNvFp8:      sgmm_name = bm64 ? @"quant_sgmm_64x64_nvfp8"    : @"quant_sgmm_32x64_nvfp8"; break;
            case QuantFmtNvFp4:      sgmm_name = bm64 ? @"quant_sgmm_64x64_nvfp4"    : @"quant_sgmm_32x64_nvfp4"; break;
            case QuantFmtInt4Row:    sgmm_name = bm64 ? @"quant_sgmm_64x64_int4_row" : @"quant_sgmm_32x64_int4_row"; break;
            default: break;
        }
        id<MTLComputePipelineState> p_sgmm = sgmm_name ? quant_get_pso(linear, sgmm_name, 0, false) : nil;
        if (p_sgmm) {
            QuantMatParams p = {inputs, rows, cols, x_f16, out_f16, 1u, tensor_scale, 1.0f, stop_addr, clamp_scale, 0u};
            [enc setComputePipelineState:p_sgmm];
            [enc setBuffer:x_buf offset:x_off atIndex:0];
            [enc setBuffer:w_buf offset:w_off atIndex:1];
            if (fmt == QuantFmtFp16 || fmt == QuantFmtBf16) {
                [enc setBuffer:y_buf offset:y_off atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
            } else if (fmt == QuantFmtInt4Affine || fmt == QuantFmtInt8Affine) {
                [enc setBuffer:w_buf offset:sc_off atIndex:2];
                [enc setBuffer:w_buf offset:bi_off atIndex:3];
                [enc setBuffer:y_buf offset:y_off atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
            } else {
                [enc setBuffer:w_buf offset:sc_off atIndex:2];
                [enc setBuffer:y_buf offset:y_off atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
            }
            [enc dispatchThreadgroups:MTLSizeMake((rows + 63u) / 64u, (inputs + sgmm_bm - 1u) / sgmm_bm, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return true;
        }
    }

simt_fallback:
    if (force_mode == 2) return false;
    {
        bool use_k4 = (rows <= 1024u && cols >= 1024u && (cols % 128u) == 0u &&
                       inputs <= (rows <= 512u ? 8u : 4u));
        bool q512_align = (cols % 256u) == 0u;
        bool use_q512 = (!use_k4 && rows >= 1024u && (rows % 4u) == 0u &&
                         cols >= 512u && q512_align && inputs <= 8u);
        uint32_t m_tile = use_q512 ? (inputs >= 4u ? 4u : inputs)
                                   : (inputs >= 8u ? 8u : inputs);
        NSString *kname = nil;
        if (use_k4) {
            switch (fmt) {
                case QuantFmtFp16:       kname = @"quant_simt_k4_fp16"; break;
                case QuantFmtBf16:       kname = @"quant_simt_k4_bf16"; break;
                case QuantFmtInt8Affine: kname = @"quant_simt_k4_int8_g64"; break;
                case QuantFmtInt8Row:    kname = @"quant_simt_k4_int8_row"; break;
                case QuantFmtMxInt8:     kname = @"quant_simt_k4_mxint8"; break;
                case QuantFmtInt4Affine: kname = @"quant_simt_k4_int4_g64"; break;
                case QuantFmtMxInt4:     kname = @"quant_simt_k4_mxint4"; break;
                case QuantFmtMxFp8:      kname = @"quant_simt_k4_mxfp8"; break;
                case QuantFmtMxFp4:      kname = @"quant_simt_k4_mxfp4"; break;
                case QuantFmtNvFp8:      kname = @"quant_simt_k4_nvfp8"; break;
                case QuantFmtNvFp4:      kname = @"quant_simt_k4_nvfp4"; break;
                case QuantFmtInt4Row:    kname = @"quant_simt_k4_int4_row"; break;
                default: use_k4 = false; break;
            }
        } else if (use_q512) {
            switch (fmt) {
                case QuantFmtFp16:       kname = @"quant_simt_q512_fp16"; break;
                case QuantFmtBf16:       kname = @"quant_simt_q512_bf16"; break;
                case QuantFmtInt8Affine: kname = @"quant_simt_q512_int8_g64"; break;
                case QuantFmtInt8Row:    kname = @"quant_simt_q512_int8_row"; break;
                case QuantFmtMxInt8:     kname = @"quant_simt_q512_mxint8"; break;
                case QuantFmtInt4Affine: kname = @"quant_simt_q512_int4_g64"; break;
                case QuantFmtMxInt4:     kname = @"quant_simt_q512_mxint4"; break;
                case QuantFmtMxFp8:      kname = @"quant_simt_q512_mxfp8"; break;
                case QuantFmtMxFp4:      kname = @"quant_simt_q512_mxfp4"; break;
                case QuantFmtNvFp8:      kname = @"quant_simt_q512_nvfp8"; break;
                case QuantFmtNvFp4:      kname = @"quant_simt_q512_nvfp4"; break;
                case QuantFmtInt4Row:    kname = @"quant_simt_q512_int4_row"; break;
                default: use_q512 = false; break;
            }
        }
        if (!use_k4 && !use_q512) {
            switch (fmt) {
                case QuantFmtFp16:       kname = @"quant_simt_fp16"; break;
                case QuantFmtBf16:       kname = @"quant_simt_bf16"; break;
                case QuantFmtInt8Affine: kname = @"quant_simt_int8_g64"; break;
                case QuantFmtInt8Row:    kname = @"quant_simt_int8_row"; break;
                case QuantFmtMxInt8:     kname = @"quant_simt_mxint8"; break;
                case QuantFmtInt4Affine: kname = @"quant_simt_int4_g64"; break;
                case QuantFmtMxInt4:     kname = @"quant_simt_mxint4"; break;
                case QuantFmtMxFp8:      kname = @"quant_simt_mxfp8"; break;
                case QuantFmtMxFp4:      kname = @"quant_simt_mxfp4"; break;
                case QuantFmtNvFp8:      kname = @"quant_simt_nvfp8"; break;
                case QuantFmtNvFp4:      kname = @"quant_simt_nvfp4"; break;
                case QuantFmtInt4Row:    kname = @"quant_simt_int4_row"; break;
                default: return false;
            }
        }
        id<MTLComputePipelineState> pso = use_q512
            ? quant_get_pso_ex(linear, kname, m_tile, x_f16 != 0u, (cols % 512u) != 0u ? 1 : 0)
            : quant_get_pso(linear, kname, m_tile, x_f16 != 0u);
        if (!pso) return false;
        QuantMatParams p = {inputs, rows, cols, x_f16, out_f16, 1u, tensor_scale, 1.0f, stop_addr, clamp_scale, 0u};
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:w_buf offset:w_off atIndex:1];
        if (fmt == QuantFmtFp16 || fmt == QuantFmtBf16) {
            [enc setBuffer:y_buf offset:y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
        } else if (fmt == QuantFmtInt4Affine || fmt == QuantFmtInt8Affine) {
            [enc setBuffer:w_buf offset:sc_off atIndex:2];
            [enc setBuffer:w_buf offset:bi_off atIndex:3];
            [enc setBuffer:y_buf offset:y_off atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
        } else {
            [enc setBuffer:w_buf offset:sc_off atIndex:2];
            [enc setBuffer:y_buf offset:y_off atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
        }
        if (use_k4) {
            [enc dispatchThreadgroups:MTLSizeMake(rows, (inputs + m_tile - 1u) / m_tile, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (use_q512) {
            uint32_t nsgs = 4u;
            uint32_t rows_per_tg = nsgs * 4u;
            [enc dispatchThreadgroups:MTLSizeMake((rows + rows_per_tg - 1u) / rows_per_tg,
                                                  (inputs + m_tile - 1u) / m_tile, 1)
                    threadsPerThreadgroup:MTLSizeMake(nsgs * 32u, 1, 1)];
        } else {
            uint32_t nsgs = (rows <= 512u) ? 1u : 4u;
            uint32_t rows_per_tg = nsgs * 2u;
            [enc dispatchThreadgroups:MTLSizeMake((rows + rows_per_tg - 1u) / rows_per_tg,
                                                  (inputs + m_tile - 1u) / m_tile, 1)
                    threadsPerThreadgroup:MTLSizeMake(nsgs * 32u, 1, 1)];
        }
        return true;
    }
}

static bool encode_quant_matmul(EmlxLinear *linear, id<MTLComputeCommandEncoder> enc,
                                uint32_t fmt, uint32_t x_f16, uint32_t out_f16,
                                id<MTLBuffer> x_buf, size_t x_off,
                                id<MTLBuffer> w_buf, size_t w_off,
                                id<MTLBuffer> y_buf, size_t y_off,
                                uint32_t cols, uint32_t rows, uint32_t inputs,
                                float tensor_scale,
                                id<MTLBuffer> work_buf, size_t work_off, size_t work_bytes,
                                uint32_t force_mode) {
    return encode_quant_matmul_ex(linear, enc, fmt, x_f16, out_f16,
                                  x_buf, x_off, w_buf, w_off, y_buf, y_off,
                                  cols, rows, inputs, tensor_scale,
                                  work_buf, work_off, work_bytes, force_mode, 0u, 0.0f);
}

typedef struct {
    uint32_t w_off;
    uint32_t sc_off;
    uint32_t bi_off;
    uint32_t out_off;
    uint32_t rows;
    uint32_t row_prefix;
    float tensor_scale;
} QuantMultiTarget;

typedef struct {
    uint32_t M;
    uint32_t K;
    uint32_t count;
    uint32_t total_rows;
    uint32_t out_f16;
    QuantMultiTarget targets[12];
} QuantMultiShape;

// Model-agnostic fused multi-projection dispatcher: runs 2..=12 quantized projections
// sharing input X (and one weight slab / output slab) in 1 GPU dispatch with 0 Split-K barriers.
static bool encode_quant_multi(EmlxLinear *linear, id<MTLComputeCommandEncoder> enc,
                               uint32_t fmt, uint32_t x_f16, uint32_t out_f16,
                               id<MTLBuffer> x_buf, size_t x_off,
                               id<MTLBuffer> w_buf, id<MTLBuffer> y_buf,
                               uint32_t cols, uint32_t inputs,
                               const size_t *w_offs, const size_t *y_offs,
                               const uint32_t *rows_arr, const float *tscales,
                               uint32_t n_targets) {
    if (n_targets < 2 || n_targets > 12 || !inputs || inputs > 8 || !cols || (cols & 7u) != 0) return false;
    NSString *kname = nil;
    switch (fmt) {
        case QuantFmtFp16:       kname = @"quant_simt_multi_fp16"; break;
        case QuantFmtBf16:       kname = @"quant_simt_multi_bf16"; break;
        case QuantFmtInt8Affine: kname = @"quant_simt_multi_int8_g64"; break;
        case QuantFmtInt8Row:    kname = @"quant_simt_multi_int8_row"; break;
        case QuantFmtMxInt8:     kname = @"quant_simt_multi_mxint8"; break;
        case QuantFmtInt4Affine: kname = @"quant_simt_multi_int4_g64"; break;
        case QuantFmtMxInt4:     kname = @"quant_simt_multi_mxint4"; break;
        case QuantFmtMxFp8:      kname = @"quant_simt_multi_mxfp8"; break;
        case QuantFmtMxFp4:      kname = @"quant_simt_multi_mxfp4"; break;
        case QuantFmtNvFp8:      kname = @"quant_simt_multi_nvfp8"; break;
        case QuantFmtNvFp4:      kname = @"quant_simt_multi_nvfp4"; break;
        case QuantFmtInt4Row:    kname = @"quant_simt_multi_int4_row"; break;
        default: return false;
    }
    QuantMultiShape ms = {0};
    ms.M = inputs;
    ms.K = cols;
    ms.count = n_targets;
    ms.out_f16 = out_f16;
    uint32_t prefix = 0;
    for (uint32_t i = 0; i < n_targets; ++i) {
        if (!rows_arr[i] || (rows_arr[i] & 1u) != 0) return false;
        size_t sc_rel = 0, bi_rel = 0;
        if (!quant_layout_offsets(fmt, rows_arr[i], cols, &sc_rel, &bi_rel, NULL)) return false;
        size_t sc_off = w_offs[i] + sc_rel;
        size_t bi_off = w_offs[i] + bi_rel;
        if (w_offs[i] > UINT32_MAX || sc_off > UINT32_MAX || bi_off > UINT32_MAX || y_offs[i] > UINT32_MAX) {
            return false;
        }
        ms.targets[i].w_off = (uint32_t)w_offs[i];
        ms.targets[i].sc_off = (uint32_t)sc_off;
        ms.targets[i].bi_off = (uint32_t)bi_off;
        ms.targets[i].out_off = (uint32_t)y_offs[i];
        ms.targets[i].rows = rows_arr[i];
        ms.targets[i].row_prefix = prefix;
        ms.targets[i].tensor_scale = tscales ? tscales[i] : 1.0f;
        prefix += rows_arr[i];
    }
    ms.total_rows = prefix;
    id<MTLComputePipelineState> pso = quant_get_pso(linear, kname, inputs, x_f16 != 0u);
    if (!pso) return false;
    uint32_t nsgs = (prefix <= 512u) ? 1u : 4u;
    uint32_t rows_per_tg = nsgs * 2u;
    [enc setComputePipelineState:pso];
    [enc setBuffer:x_buf offset:x_off atIndex:0];
    [enc setBuffer:w_buf offset:0 atIndex:1];
    [enc setBuffer:y_buf offset:0 atIndex:2];
    [enc setBytes:&ms length:sizeof(ms) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((prefix + rows_per_tg - 1u) / rows_per_tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(nsgs * 32u, 1, 1)];
    return true;
}

// Encodes fused SwiGLU Y[M, N] = silu(X @ Wg^T) * (X @ Wu^T) using Metal 4.1 NAX
// (Split-K parallel gate+up when scratch is available for ~2x faster small-M SwiGLU!),
// falling back to single-pass NAX or coalesced SIMT.
static bool encode_quant_swiglu(EmlxLinear *linear, id<MTLComputeCommandEncoder> enc,
                                uint32_t fmt, uint32_t x_f16, uint32_t out_f16,
                                id<MTLBuffer> x_buf, size_t x_off,
                                id<MTLBuffer> w_buf, size_t wg_off, size_t wu_off,
                                id<MTLBuffer> y_buf, size_t y_off,
                                uint32_t cols, uint32_t rows, uint32_t inputs,
                                float ts_g, float ts_u,
                                id<MTLBuffer> work_buf, size_t work_off, size_t work_bytes) {
    size_t sc_rel = 0;
    if (!inputs || !rows || !cols || !quant_layout_offsets(fmt, rows, cols, &sc_rel, NULL, NULL)) {
        return false;
    }
    bool dense = (fmt == QuantFmtFp16 || fmt == QuantFmtBf16);
    bool is_fp8 = (fmt == QuantFmtMxFp8 || fmt == QuantFmtNvFp8);
    // Hardware Metal 4.1 NAX Fused SwiGLU
    if (x_f16 && fmt != QuantFmtBf16 && rows >= 1024u && inputs >= (is_fp8 ? 1u : 4u) &&
        quant_nax_supported_shape(linear, fmt, rows, cols)) {
        uint32_t BM = (inputs >= 64u) ? 64u : 16u;
        // Split-K parallel gate+up (2*splits TGs per N-tile) saturates all 40 cores at small M!
        if (BM == 16u && work_buf && inputs <= 16u) {
            uint32_t ka = quant_nax_k_align(fmt);
            size_t one_plane = (size_t)inputs * rows * sizeof(float);
            uint32_t best_sp = 0u;
            for (uint32_t sp = 1u; sp <= 4u; sp <<= 1u) {
                if ((size_t)(2u * sp) * one_plane <= work_bytes &&
                    (cols % sp == 0u) && ((cols / sp) % ka == 0u) && (cols / sp) >= 512u) {
                    best_sp = sp;
                }
            }
            NSString *sk_name = nil;
            if (best_sp >= 2u) {
                switch (fmt) {
                    case QuantFmtFp16:    sk_name = @"quant_nax_swiglu_fp16_sk_16x64"; break;
                    case QuantFmtMxFp4:   sk_name = @"quant_nax_swiglu_mxfp4_sk_16x64"; break;
                    case QuantFmtMxInt4:  sk_name = @"quant_nax_swiglu_mxint4_sk_16x64"; break;
                    case QuantFmtMxFp8:   sk_name = @"quant_nax_swiglu_mxfp8_sk_16x64"; break;
                    case QuantFmtMxInt8:  sk_name = @"quant_nax_swiglu_mxint8_sk_16x64"; break;
                    case QuantFmtNvFp8:   sk_name = @"quant_nax_swiglu_nvfp8_sk_16x64"; break;
                    case QuantFmtInt8Row: sk_name = @"quant_nax_swiglu_int8_row_sk_16x64"; break;
                    default: break;
                }
            }
            bool row_scaled = (fmt == QuantFmtInt8Row || fmt == QuantFmtNvFp8);
            id<MTLComputePipelineState> p_sk = sk_name ? quant_get_pso(linear, sk_name, 0, false) : nil;
            id<MTLComputePipelineState> p_red = p_sk ? quant_get_pso(
                linear, row_scaled ? @"quant_reduce_swiglu_row" : @"quant_reduce_swiglu", 0, false) : nil;
            if (p_sk && p_red) {
                if (enc.dispatchType != MTLDispatchTypeSerial) {
                    id<MTLResource> wr = work_buf;
                    [enc memoryBarrierWithResources:&wr count:1];
                }
                QuantMatParams p = {inputs, rows, cols, 1u, out_f16, best_sp, ts_g, ts_u, 0u, 0.0f, 0u};
                [enc setComputePipelineState:p_sk];
                [enc setBuffer:x_buf offset:x_off atIndex:0];
                [enc setBuffer:w_buf offset:wg_off atIndex:1];
                [enc setBuffer:w_buf offset:(dense ? wg_off : wg_off + sc_rel) atIndex:2];
                [enc setBuffer:w_buf offset:wu_off atIndex:3];
                [enc setBuffer:w_buf offset:(dense ? wu_off : wu_off + sc_rel) atIndex:4];
                [enc setBuffer:work_buf offset:work_off atIndex:5];
                [enc setBytes:&p length:sizeof(p) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((rows + 63u) / 64u, 1, 2u * best_sp)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (enc.dispatchType != MTLDispatchTypeSerial) {
                    id<MTLResource> wr = work_buf;
                    [enc memoryBarrierWithResources:&wr count:1];
                }
                uint32_t total = inputs * rows;
                [enc setComputePipelineState:p_red];
                [enc setBuffer:work_buf offset:work_off atIndex:0];
                if (row_scaled) {
                    [enc setBuffer:w_buf offset:wg_off + sc_rel atIndex:1];
                    [enc setBuffer:w_buf offset:wu_off + sc_rel atIndex:2];
                    [enc setBuffer:y_buf offset:y_off atIndex:3];
                    [enc setBytes:&p length:sizeof(p) atIndex:4];
                } else {
                    [enc setBuffer:y_buf offset:y_off atIndex:1];
                    [enc setBytes:&p length:sizeof(p) atIndex:2];
                }
                [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return true;
            }
        }
        NSString *nax_name = nil;
        switch (fmt) {
            case QuantFmtFp16:    nax_name = BM == 64 ? @"quant_nax_swiglu_fp16_64x64"     : @"quant_nax_swiglu_fp16_16x64"; break;
            case QuantFmtMxFp4:   nax_name = BM == 64 ? @"quant_nax_swiglu_mxfp4_64x64"    : @"quant_nax_swiglu_mxfp4_16x64"; break;
            case QuantFmtMxInt4:  nax_name = BM == 64 ? @"quant_nax_swiglu_mxint4_64x64"   : @"quant_nax_swiglu_mxint4_16x64"; break;
            case QuantFmtMxFp8:   nax_name = BM == 64 ? @"quant_nax_swiglu_mxfp8_64x64"    : @"quant_nax_swiglu_mxfp8_16x64"; break;
            case QuantFmtMxInt8:  nax_name = BM == 64 ? @"quant_nax_swiglu_mxint8_64x64"   : @"quant_nax_swiglu_mxint8_16x64"; break;
            case QuantFmtNvFp8:   nax_name = BM == 64 ? @"quant_nax_swiglu_nvfp8_64x64"    : @"quant_nax_swiglu_nvfp8_16x64"; break;
            case QuantFmtInt8Row: nax_name = BM == 64 ? @"quant_nax_swiglu_int8_row_64x64" : @"quant_nax_swiglu_int8_row_16x64"; break;
            default: break;
        }
        id<MTLComputePipelineState> p_nax = nax_name ? quant_get_pso(linear, nax_name, 0, false) : nil;
        if (p_nax) {
            QuantMatParams p = {inputs, rows, cols, 1u, out_f16, 1u, ts_g, ts_u, 0u, 0.0f, 0u};
            [enc setComputePipelineState:p_nax];
            [enc setBuffer:x_buf offset:x_off atIndex:0];
            [enc setBuffer:w_buf offset:wg_off atIndex:1];
            [enc setBuffer:w_buf offset:(dense ? wg_off : wg_off + sc_rel) atIndex:2];
            [enc setBuffer:w_buf offset:wu_off atIndex:3];
            [enc setBuffer:w_buf offset:(dense ? wu_off : wu_off + sc_rel) atIndex:4];
            [enc setBuffer:y_buf offset:y_off atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((rows + 63u) / 64u, (inputs + BM - 1u) / BM, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return true;
        }
    }

    NSString *kname = nil;
    switch (fmt) {
        case QuantFmtFp16:    kname = @"quant_swiglu_fp16"; break;
        case QuantFmtBf16:    kname = @"quant_swiglu_bf16"; break;
        case QuantFmtMxInt4:  kname = @"quant_swiglu_mxint4"; break;
        case QuantFmtMxFp4:   kname = @"quant_swiglu_mxfp4"; break;
        case QuantFmtNvFp4:   kname = @"quant_swiglu_nvfp4"; break;
        case QuantFmtMxInt8:  kname = @"quant_swiglu_mxint8"; break;
        case QuantFmtMxFp8:   kname = @"quant_swiglu_mxfp8"; break;
        case QuantFmtNvFp8:   kname = @"quant_swiglu_nvfp8"; break;
        case QuantFmtInt8Row: kname = @"quant_swiglu_int8_row"; break;
        case QuantFmtInt4Row: kname = @"quant_swiglu_int4_row"; break;
        default: return false;
    }
    uint32_t m_tile = inputs >= 8u ? 8u : inputs;
    id<MTLComputePipelineState> pso = quant_get_pso(linear, kname, m_tile, x_f16 != 0u);
    if (!pso) return false;
    QuantMatParams p = {inputs, rows, cols, x_f16, out_f16, 1u, ts_g, ts_u, 0u, 0.0f, 0u};
    [enc setComputePipelineState:pso];
    [enc setBuffer:x_buf offset:x_off atIndex:0];
    [enc setBuffer:w_buf offset:wg_off atIndex:1];
    [enc setBuffer:w_buf offset:(dense ? wg_off : wg_off + sc_rel) atIndex:2];
    [enc setBuffer:w_buf offset:wu_off atIndex:3];
    [enc setBuffer:w_buf offset:(dense ? wu_off : wu_off + sc_rel) atIndex:4];
    [enc setBuffer:y_buf offset:y_off atIndex:5];
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    uint32_t nsgs = (rows <= 256u) ? 1u : 4u;
    [enc dispatchThreadgroups:MTLSizeMake((rows + nsgs - 1u) / nsgs,
                                          (inputs + m_tile - 1u) / m_tile, 1)
            threadsPerThreadgroup:MTLSizeMake(nsgs * 32u, 1, 1)];
    return true;
}

// ============================================================================
// Post-projection activation helpers for universal QuantFormat target models
// ============================================================================

static id<MTLBuffer> quant_ensure_scratch(EmlxLinear *linear, size_t bytes) {
    if (!linear || !linear->queue || !linear->queue.device) return nil;
    // Pre-size to at least 64 MiB so mid-command-buffer projections never trigger
    // reallocation; if a larger slab ever grows it, retain `old` in priv_pool so
    // any unretained command-buffer reference stays valid until completion.
    const size_t min_bytes = 64u * 1024u * 1024u;
    if (bytes < min_bytes) bytes = min_bytes;
    bytes = quant_align256(bytes);
    if (linear->quant_scratch && linear->quant_scratch.length >= bytes) {
        return linear->quant_scratch;
    }
    id<MTLBuffer> old = linear->quant_scratch;
    id<MTLBuffer> buf = [linear->queue.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    if (buf) {
        if (old) {
            if (linear->priv_pool) {
                @synchronized(linear->priv_pool) {
                    [linear->priv_pool->bufs addObject:old];
                }
            } else {
                mtl4_untrack_buffer(old);
            }
        }
        linear->quant_scratch = buf;
    }
    return linear->quant_scratch;
}

static bool encode_quant_post_act_stop(EmlxLinear *linear, id<MTLComputeCommandEncoder> enc,
                                       NSString *kname, id<MTLBuffer> buf0, size_t off0,
                                       id<MTLBuffer> buf1, size_t off1, uint32_t count,
                                       float scale, uint64_t stop_addr) {
    id<MTLComputePipelineState> pso = quant_get_pso(linear, kname, 0, false);
    if (!pso || !count) return false;
    if (enc.dispatchType != MTLDispatchTypeSerial) {
        id<MTLResource> r0 = buf0;
        [enc memoryBarrierWithResources:&r0 count:1];
    }
    QuantActPostParams pp = {count, scale, stop_addr};
    [enc setComputePipelineState:pso];
    [enc setBuffer:buf0 offset:off0 atIndex:0];
    if (buf1) {
        [enc setBuffer:buf1 offset:off1 atIndex:1];
        [enc setBytes:&pp length:sizeof(pp) atIndex:2];
    } else {
        [enc setBytes:&pp length:sizeof(pp) atIndex:1];
    }
    [enc dispatchThreads:MTLSizeMake(count, 1, 1)
   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)count), 1, 1)];
    return true;
}

static bool encode_quant_post_act(EmlxLinear *linear, id<MTLComputeCommandEncoder> enc,
                                  NSString *kname, id<MTLBuffer> buf0, size_t off0,
                                  id<MTLBuffer> buf1, size_t off1, uint32_t count, float scale) {
    return encode_quant_post_act_stop(linear, enc, kname, buf0, off0, buf1, off1, count, scale, 0u);
}

void emlx_linear_set_act_quant(void *handle, uint32_t mode) {
    if (!handle) return;
    EmlxLinear *linear = (__bridge EmlxLinear *)handle;
    linear->act_quant = mode <= ActQuantMxFp4 ? mode : ActQuantAuto;
}

uint32_t emlx_linear_get_act_quant(void *handle) {
    if (!handle) return ActQuantAuto;
    EmlxLinear *linear = (__bridge EmlxLinear *)handle;
    return linear->act_quant;
}

// ============================================================================
// Public C FFI for standalone emlx::quant::QuantEngine / GpuQuantMatrix
// ============================================================================

bool emlx_quant_has_metal41(void *linear_handle) {
    if (!linear_handle) return false;
    EmlxLinear *linear = (__bridge EmlxLinear *)linear_handle;
    return linear->has_metal41;
}

void *emlx_quant_upload(void *linear_handle, const uint8_t *bytes, size_t len,
                        char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)linear_handle;
        id<MTLDevice> dev = linear->queue.device;
        if (!bytes || !len || len > dev.maxBufferLength) {
            report(error, capacity, @"Invalid quantized weight buffer size");
            return NULL;
        }
        id<MTLBuffer> stage = [dev newBufferWithBytes:bytes length:len options:MTLResourceStorageModeShared];
        id<MTLBuffer> priv = [dev newBufferWithLength:len options:MTLResourceStorageModePrivate];
        if (!stage || !priv) {
            report(error, capacity, @"Could not allocate GPU buffer for quantized weights");
            return NULL;
        }
        id<MTLCommandBuffer> cb = [linear->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!cb || !blit) {
            report(error, capacity, @"Could not upload quantized weights");
            return NULL;
        }
        [blit copyFromBuffer:stage sourceOffset:0 toBuffer:priv destinationOffset:0 size:len];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            report(error, capacity, cb.error.localizedDescription ?: @"Quantized weight upload failed");
            return NULL;
        }
        return (__bridge_retained void *)priv;
    }
}

void emlx_quant_drop(void *buf_handle) {
    @autoreleasepool {
        if (buf_handle) {
            id<MTLBuffer> b = (__bridge_transfer id<MTLBuffer>)buf_handle;
            mtl4_untrack_buffer(b);
        }
    }
}

static inline size_t quant_work_bytes_needed(uint32_t inputs, uint32_t rows, uint32_t cols) {
    size_t cast_b = quant_align256((size_t)inputs * cols * 2u);
    size_t i8_b = quant_align256((size_t)inputs * cols) + quant_align256((size_t)inputs * sizeof(float));
    size_t split_b = (inputs <= 32u) ? quant_align256((size_t)8u * inputs * rows * sizeof(float)) : 0u;
    size_t need = cast_b + split_b;
    return need > i8_b ? need : i8_b;
}

bool emlx_quant_matmul(void *linear_handle, uint32_t fmt, uint32_t rows, uint32_t cols,
                       uint32_t inputs, float tensor_scale,
                       const float *x_f32, void *w_handle, float *out_f32,
                       uint32_t force_mode, char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)linear_handle;
        id<MTLDevice> dev = linear->queue.device;
        id<MTLBuffer> w_buf = (__bridge id<MTLBuffer>)w_handle;
        size_t expected_bytes = 0;
        if (!x_f32 || !w_buf || !out_f32 || !inputs || !rows || !cols ||
            !quant_layout_offsets(fmt, rows, cols, NULL, NULL, &expected_bytes) ||
            w_buf.length < expected_bytes) {
            report(error, capacity, @"Invalid quantized matmul arguments");
            return false;
        }
        size_t x_bytes = (size_t)inputs * cols * sizeof(float);
        size_t y_bytes = (size_t)inputs * rows * sizeof(float);
        size_t work_bytes = quant_work_bytes_needed(inputs, rows, cols);
        id<MTLBuffer> x_buf = [dev newBufferWithBytes:x_f32 length:x_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> y_buf = [dev newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> work_buf = [dev newBufferWithLength:work_bytes options:MTLResourceStorageModePrivate];
        if (!x_buf || !y_buf || !work_buf) {
            report(error, capacity, @"Could not allocate quantized matmul I/O buffers");
            return false;
        }
        id<MTLCommandBuffer> cb = sync_command_buffer(linear->queue);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!cb || !enc) {
            report(error, capacity, @"Could not create quantized matmul encoder");
            return false;
        }
        bool ok = encode_quant_matmul(linear, enc, fmt, 0u, 0u,
                                      x_buf, 0, w_buf, 0, y_buf, 0,
                                      cols, rows, inputs, tensor_scale,
                                      work_buf, 0, work_bytes, force_mode);
        [enc endEncoding];
        if (!ok) {
            report(error, capacity, @"Unsupported quantized matmul format/mode/shape");
            return false;
        }
        [cb commit];
        [cb waitUntilCompleted];
        linear->waits += 1;
        if (cb.status != MTLCommandBufferStatusCompleted) {
            report(error, capacity, cb.error.localizedDescription ?: @"Quantized matmul GPU execution failed");
            return false;
        }
        memcpy(out_f32, y_buf.contents, y_bytes);
        return true;
    }
}

bool emlx_quant_swiglu(void *linear_handle, uint32_t fmt, uint32_t rows, uint32_t cols,
                       uint32_t inputs, float ts_g, float ts_u,
                       const float *x_f32, void *wg_handle, void *wu_handle,
                       float *out_f32, bool io_f16, char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)linear_handle;
        id<MTLDevice> dev = linear->queue.device;
        id<MTLBuffer> wg_buf = (__bridge id<MTLBuffer>)wg_handle;
        id<MTLBuffer> wu_buf = (__bridge id<MTLBuffer>)wu_handle;
        size_t sc_rel = 0, expected_bytes = 0;
        if (!x_f32 || !wg_buf || !wu_buf || !out_f32 || !inputs || !rows || !cols ||
            !quant_layout_offsets(fmt, rows, cols, &sc_rel, NULL, &expected_bytes) ||
            wg_buf.length < expected_bytes || wu_buf.length < expected_bytes) {
            report(error, capacity, @"Invalid quantized SwiGLU arguments");
            return false;
        }
        size_t x_elems = (size_t)inputs * cols;
        size_t y_elems = (size_t)inputs * rows;
        id<MTLBuffer> x_buf = [dev newBufferWithLength:x_elems * (io_f16 ? sizeof(_Float16) : sizeof(float))
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> y_buf = [dev newBufferWithLength:y_elems * (io_f16 ? sizeof(_Float16) : sizeof(float))
                                               options:MTLResourceStorageModeShared];
        if (!x_buf || !y_buf) {
            report(error, capacity, @"Could not allocate quantized SwiGLU I/O buffers");
            return false;
        }
        if (io_f16) {
            _Float16 *dst = (_Float16 *)x_buf.contents;
            for (size_t i = 0; i < x_elems; ++i) dst[i] = (_Float16)x_f32[i];
        } else {
            memcpy(x_buf.contents, x_f32, x_elems * sizeof(float));
        }
        id<MTLCommandBuffer> cb = sync_command_buffer(linear->queue);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!cb || !enc) {
            report(error, capacity, @"Could not create quantized SwiGLU encoder");
            return false;
        }
        // Encode directly against two separate MTLBuffers (wg_buf, wu_buf).
        bool dense = (fmt == QuantFmtFp16 || fmt == QuantFmtBf16);
        bool is_fp8 = (fmt == QuantFmtMxFp8 || fmt == QuantFmtNvFp8);
        bool dispatched = false;
        if (io_f16 && fmt != QuantFmtBf16 && rows >= 1024u && inputs >= (is_fp8 ? 1u : 4u) &&
            quant_nax_supported_shape(linear, fmt, rows, cols)) {
            uint32_t BM = (inputs >= 64u) ? 64u : 16u;
            NSString *nax_name = nil;
            switch (fmt) {
                case QuantFmtFp16:    nax_name = BM == 64 ? @"quant_nax_swiglu_fp16_64x64"     : @"quant_nax_swiglu_fp16_16x64"; break;
                case QuantFmtMxFp4:   nax_name = BM == 64 ? @"quant_nax_swiglu_mxfp4_64x64"    : @"quant_nax_swiglu_mxfp4_16x64"; break;
                case QuantFmtMxInt4:  nax_name = BM == 64 ? @"quant_nax_swiglu_mxint4_64x64"   : @"quant_nax_swiglu_mxint4_16x64"; break;
                case QuantFmtMxFp8:   nax_name = BM == 64 ? @"quant_nax_swiglu_mxfp8_64x64"    : @"quant_nax_swiglu_mxfp8_16x64"; break;
                case QuantFmtMxInt8:  nax_name = BM == 64 ? @"quant_nax_swiglu_mxint8_64x64"   : @"quant_nax_swiglu_mxint8_16x64"; break;
                case QuantFmtNvFp8:   nax_name = BM == 64 ? @"quant_nax_swiglu_nvfp8_64x64"    : @"quant_nax_swiglu_nvfp8_16x64"; break;
                case QuantFmtInt8Row: nax_name = BM == 64 ? @"quant_nax_swiglu_int8_row_64x64" : @"quant_nax_swiglu_int8_row_16x64"; break;
                default: break;
            }
            id<MTLComputePipelineState> p_nax = nax_name ? quant_get_pso(linear, nax_name, 0, false) : nil;
            if (p_nax) {
                QuantMatParams p = {inputs, rows, cols, 1u, 1u, 1u, ts_g, ts_u, 0u, 0.0f, 0u};
                [enc setComputePipelineState:p_nax];
                [enc setBuffer:x_buf offset:0 atIndex:0];
                [enc setBuffer:wg_buf offset:0 atIndex:1];
                [enc setBuffer:wg_buf offset:(dense ? 0 : sc_rel) atIndex:2];
                [enc setBuffer:wu_buf offset:0 atIndex:3];
                [enc setBuffer:wu_buf offset:(dense ? 0 : sc_rel) atIndex:4];
                [enc setBuffer:y_buf offset:0 atIndex:5];
                [enc setBytes:&p length:sizeof(p) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((rows + 63u) / 64u, (inputs + BM - 1u) / BM, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                dispatched = true;
            }
        }
        if (!dispatched) {
            NSString *kname = nil;
            switch (fmt) {
                case QuantFmtFp16:    kname = @"quant_swiglu_fp16"; break;
                case QuantFmtBf16:    kname = @"quant_swiglu_bf16"; break;
                case QuantFmtMxInt4:  kname = @"quant_swiglu_mxint4"; break;
                case QuantFmtMxFp4:   kname = @"quant_swiglu_mxfp4"; break;
                case QuantFmtNvFp4:   kname = @"quant_swiglu_nvfp4"; break;
                case QuantFmtMxInt8:  kname = @"quant_swiglu_mxint8"; break;
                case QuantFmtMxFp8:   kname = @"quant_swiglu_mxfp8"; break;
                case QuantFmtNvFp8:   kname = @"quant_swiglu_nvfp8"; break;
                case QuantFmtInt8Row: kname = @"quant_swiglu_int8_row"; break;
                case QuantFmtInt4Row: kname = @"quant_swiglu_int4_row"; break;
                default:
                    [enc endEncoding];
                    report(error, capacity, @"Unsupported format for fused quantized SwiGLU");
                    return false;
            }
            uint32_t m_tile = inputs >= 8u ? 8u : inputs;
            id<MTLComputePipelineState> pso = quant_get_pso(linear, kname, m_tile, io_f16);
            if (!pso) {
                [enc endEncoding];
                report(error, capacity, @"Could not load quantized SwiGLU pipeline");
                return false;
            }
            QuantMatParams p = {inputs, rows, cols, io_f16 ? 1u : 0u, io_f16 ? 1u : 0u, 1u, ts_g, ts_u, 0u, 0.0f, 0u};
            [enc setComputePipelineState:pso];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:wg_buf offset:0 atIndex:1];
            [enc setBuffer:wg_buf offset:(dense ? 0 : sc_rel) atIndex:2];
            [enc setBuffer:wu_buf offset:0 atIndex:3];
            [enc setBuffer:wu_buf offset:(dense ? 0 : sc_rel) atIndex:4];
            [enc setBuffer:y_buf offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            uint32_t nsgs = (rows <= 256u) ? 1u : 4u;
            [enc dispatchThreadgroups:MTLSizeMake((rows + nsgs - 1u) / nsgs,
                                                  (inputs + m_tile - 1u) / m_tile, 1)
                    threadsPerThreadgroup:MTLSizeMake(nsgs * 32u, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        linear->waits += 1;
        if (cb.status != MTLCommandBufferStatusCompleted) {
            report(error, capacity, cb.error.localizedDescription ?: @"Quantized SwiGLU GPU execution failed");
            return false;
        }
        if (io_f16) {
            const _Float16 *src = (const _Float16 *)y_buf.contents;
            for (size_t i = 0; i < y_elems; ++i) out_f32[i] = (float)src[i];
        } else {
            memcpy(out_f32, y_buf.contents, y_elems * sizeof(float));
        }
        return true;
    }
}

// Measures pure GPU execution time (microseconds per matmul) cycling through `ring`
// distinct private-memory weight matrices to prevent SLC reuse.
bool emlx_quant_bench_ring(void *linear_handle, uint32_t fmt, uint32_t rows, uint32_t cols,
                           uint32_t inputs, float tensor_scale, uint32_t x_f16,
                           void *const *w_handles, uint32_t ring, uint32_t iters,
                           uint32_t force_mode, double *out_us_per_iter,
                           char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)linear_handle;
        id<MTLDevice> dev = linear->queue.device;
        if (!w_handles || !ring || !iters || !inputs || !rows || !cols || !out_us_per_iter) {
            report(error, capacity, @"Invalid quantized bench_ring arguments");
            return false;
        }
        size_t x_bytes = (size_t)inputs * cols * (x_f16 ? sizeof(_Float16) : sizeof(float));
        size_t y_bytes = (size_t)inputs * rows * sizeof(float);
        size_t work_bytes = quant_work_bytes_needed(inputs, rows, cols);
        id<MTLBuffer> x_buf = [dev newBufferWithLength:x_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> y_buf = [dev newBufferWithLength:y_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> work_buf = [dev newBufferWithLength:work_bytes options:MTLResourceStorageModePrivate];
        if (!x_buf || !y_buf || !work_buf) {
            report(error, capacity, @"Could not allocate bench_ring scratch buffers");
            return false;
        }
        double (^run_pass)(bool *) = ^double(bool *ok_out) {
            id<MTLCommandBuffer> cb = sync_command_buffer(linear->queue);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!cb || !enc) { *ok_out = false; return 0.0; }
            for (uint32_t i = 0; i < iters; ++i) {
                id<MTLBuffer> wb = (__bridge id<MTLBuffer>)w_handles[i % ring];
                if (!encode_quant_matmul(linear, enc, fmt, x_f16, 0u,
                                         x_buf, 0, wb, 0, y_buf, 0,
                                         cols, rows, inputs, tensor_scale,
                                         work_buf, 0, work_bytes, force_mode)) {
                    [enc endEncoding];
                    *ok_out = false;
                    return 0.0;
                }
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) { *ok_out = false; return 0.0; }
            *ok_out = true;
            return (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / (double)iters;
        };
        bool ok = false;
        (void)run_pass(&ok); // warmup + PSO cache
        if (!ok) { report(error, capacity, @"bench_ring warmup failed"); return false; }
        double samples[5];
        for (int t = 0; t < 5; ++t) {
            samples[t] = run_pass(&ok);
            if (!ok) { report(error, capacity, @"bench_ring timed pass failed"); return false; }
        }
        for (int i = 1; i < 5; ++i) {
            double v = samples[i]; int j = i - 1;
            while (j >= 0 && samples[j] > v) { samples[j + 1] = samples[j]; --j; }
            samples[j + 1] = v;
        }
        *out_us_per_iter = samples[2];
        return true;
    }
}
