// Part of linear.m: Generic single-command-buffer Metal primitive engine.

typedef enum {
    PrimPsoRmsNorm = 0, PrimPsoVecOp, PrimPsoL2Clip, PrimPsoRopeNeoX,
    PrimPsoCausalConv1d, PrimPsoBlockAttnRes, PrimPsoKvWrite, PrimPsoGqaAttn,
    PrimPsoRouterTopK,
    PrimPsoMoeW13NvFp4, PrimPsoMoeW13MxFp8, PrimPsoMoeW13MxFp4, PrimPsoMoeW13Bf16,
    PrimPsoMoeW2NvFp4,  PrimPsoMoeW2MxFp8,  PrimPsoMoeW2MxFp4,  PrimPsoMoeW2Bf16,
    PrimPsoGreedyTiles,
    PrimPsoLoraA, PrimPsoLoraBAdd, PrimPsoMoeLoraA, PrimPsoMoeLoraW2Add,
    PrimPsoCount
} PrimPsoIdx;

@interface EmlxPrimState : NSObject {
@public
    id<MTLComputePipelineState> pso[PrimPsoCount];
    id<MTLBuffer> dummy_buf;
}
@end
@implementation EmlxPrimState
- (void)dealloc {
    if (dummy_buf) mtl4_untrack_buffer(dummy_buf);
}
@end

static EmlxPrimState *prim_ensure_pipelines(EmlxLinear *linear, char *error, size_t capacity) {
    if (linear->prim) return (EmlxPrimState *)linear->prim;
    id<MTLDevice> device = linear->queue.device;
    id<MTLLibrary> lib = linear->library;
    EmlxPrimState *st = [EmlxPrimState new];
    if (!st || !lib) {
        report(error, capacity, @"Could not initialize Metal primitive engine");
        return nil;
    }
    static NSString *const kNames[PrimPsoCount] = {
        @"prim_rms_norm", @"prim_vec_op", @"prim_l2_clip", @"prim_rope_neox",
        @"prim_causal_conv1d", @"prim_block_attn_res", @"prim_kv_write",
        @"prim_gqa_attn", @"prim_router_topk_check",
        @"prim_moe_w13_nvfp4", @"prim_moe_w13_mxfp8", @"prim_moe_w13_mxfp4", @"prim_moe_w13_bf16",
        @"prim_moe_w2_nvfp4",  @"prim_moe_w2_mxfp8",  @"prim_moe_w2_mxfp4",  @"prim_moe_w2_bf16",
        @"m5_greedy_tiles",
        @"prim_lora_a", @"prim_lora_b_add", @"prim_moe_lora_a", @"prim_moe_lora_w2_add"
    };
    NSError *err = nil;
    for (size_t i = 0; i < PrimPsoCount; ++i) {
        id<MTLFunction> fn = [lib newFunctionWithName:kNames[i]];
        if (!fn) {
            report(error, capacity, [NSString stringWithFormat:@"Missing primitive kernel %@", kNames[i]]);
            return nil;
        }
        st->pso[i] = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!st->pso[i]) {
            report(error, capacity, err.localizedDescription ?: @"Primitive pipeline creation failed");
            return nil;
        }
    }
    st->dummy_buf = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
    if (!st->dummy_buf) {
        report(error, capacity, @"Could not allocate primitive dummy buffer");
        return nil;
    }
    memset(st->dummy_buf.contents, 0, 256);
    linear->prim = st;
    return st;
}

typedef enum {
    PrimOpBarrier = 0, PrimOpRmsNorm, PrimOpVec, PrimOpL2Clip, PrimOpRopeNeoX,
    PrimOpCausalConv1d, PrimOpBlockAttnRes, PrimOpKvWrite, PrimOpGqaAttn,
    PrimOpLinear, PrimOpRouterTopK, PrimOpMoeW13Act, PrimOpMoeW2Combine, PrimOpGreedyArgmax,
    PrimOpLoraAdd, PrimOpMoeLoraA, PrimOpMoeLoraW2Add
} PrimOpCode;

// Flat op descriptor mirrored verbatim by `NativePrimOp` in `src/backend/metal.rs`.
typedef struct {
    uint32_t op;
    uint32_t u[13];
    float f[4];
    uint16_t b[8];
    size_t o[8];
    void *w0;
    size_t wo0;
} PrimOp;

static inline id<MTLBuffer> prim_buf(void *const *bufs, size_t n_bufs, uint16_t idx, id<MTLBuffer> dummy) {
    return (idx == UINT16_MAX || (size_t)idx >= n_bufs || !bufs[idx])
        ? dummy : (__bridge id<MTLBuffer>)bufs[idx];
}

static inline void prim_bind_and_dispatch(id<MTLComputeCommandEncoder> enc,
                                          id<MTLComputePipelineState> pso,
                                          const void *params, size_t params_len,
                                          void *const *bufs, size_t n_bufs, id<MTLBuffer> dummy,
                                          const PrimOp *op, size_t n_op_bufs,
                                          id<MTLBuffer> stop_buf, size_t stop_off,
                                          MTLSize grid, MTLSize tg) {
    [enc setComputePipelineState:pso];
    [enc setBytes:params length:params_len atIndex:0];
    for (size_t k = 0; k < n_op_bufs; ++k) {
        [enc setBuffer:prim_buf(bufs, n_bufs, op->b[k], dummy) offset:op->o[k] atIndex:1 + k];
    }
    [enc setBuffer:stop_buf offset:stop_off atIndex:1 + n_op_bufs];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

static inline id<MTLComputePipelineState> prim_moe_pso(EmlxPrimState *st, uint32_t fmt, bool w2) {
    int base = w2 ? PrimPsoMoeW2NvFp4 : PrimPsoMoeW13NvFp4;
    switch (fmt) {
        case QuantFmtNvFp4: return st->pso[base + 0];
        case QuantFmtMxFp8: return st->pso[base + 1];
        case QuantFmtMxFp4: return st->pso[base + 2];
        case QuantFmtBf16:  return st->pso[base + 3];
        default:            return nil;
    }
}

void *emlx_prim_alloc_buf(void *handle, size_t bytes, bool shared) {
    @autoreleasepool {
        if (!handle || bytes == 0) return NULL;
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        MTLResourceOptions opts = shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
        id<MTLBuffer> buf = [linear->queue.device newBufferWithLength:bytes options:opts];
        if (!buf) return NULL;
        if (shared) memset(buf.contents, 0, bytes);
        return (__bridge_retained void *)buf;
    }
}

void *emlx_prim_buf_contents(void *buf_handle) {
    if (!buf_handle) return NULL;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buf_handle;
    return (buf.storageMode == MTLStorageModeShared) ? buf.contents : NULL;
}

uint64_t emlx_prim_buf_gpu_addr(void *buf_handle) {
    return buf_handle ? ((__bridge id<MTLBuffer>)buf_handle).gpuAddress : 0u;
}

void emlx_prim_drop_buf(void *buf_handle) {
    @autoreleasepool {
        if (!buf_handle) return;
        id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)buf_handle;
        mtl4_untrack_buffer(buf);
    }
}

bool emlx_prim_zero_buf(void *handle, void *buf_handle, size_t offset, size_t bytes) {
    @autoreleasepool {
        if (!handle || !buf_handle || bytes == 0) return false;
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buf_handle;
        if (offset + bytes > buf.length) return false;
        if (buf.storageMode == MTLStorageModeShared) {
            memset((uint8_t *)buf.contents + offset, 0, bytes);
            return true;
        }
        id<MTLCommandBuffer> cmd = sync_command_buffer(linear->queue);
        id<MTLBlitCommandEncoder> blit = cmd ? [cmd blitCommandEncoder] : nil;
        if (!blit) return false;
        [blit fillBuffer:buf range:NSMakeRange(offset, bytes) value:0];
        [blit endEncoding];
        [cmd commit];
        ++linear->waits;
        [cmd waitUntilCompleted];
        return cmd.status == MTLCommandBufferStatusCompleted;
    }
}

bool emlx_prim_copy_buf(void *handle, void *src_handle, size_t src_off,
                        void *dst_handle, size_t dst_off, size_t bytes) {
    @autoreleasepool {
        if (!handle || !src_handle || !dst_handle || bytes == 0) return false;
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        id<MTLBuffer> src = (__bridge id<MTLBuffer>)src_handle;
        id<MTLBuffer> dst = (__bridge id<MTLBuffer>)dst_handle;
        if (src_off + bytes > src.length || dst_off + bytes > dst.length) return false;
        id<MTLCommandBuffer> cmd = sync_command_buffer(linear->queue);
        id<MTLBlitCommandEncoder> blit = cmd ? [cmd blitCommandEncoder] : nil;
        if (!blit) return false;
        [blit copyFromBuffer:src sourceOffset:src_off toBuffer:dst destinationOffset:dst_off size:bytes];
        [blit endEncoding];
        [cmd commit];
        ++linear->waits;
        [cmd waitUntilCompleted];
        return cmd.status == MTLCommandBufferStatusCompleted;
    }
}

bool emlx_prim_exec(void *handle,
                    void *const *bufs, size_t n_bufs,
                    void *const *slabs, size_t n_slabs,
                    uint16_t stop_buf_idx, size_t stop_off,
                    const PrimOp *ops, size_t n_ops,
                    char *error, size_t capacity) {
    @autoreleasepool {
        if (!handle || (!ops && n_ops > 0)) {
            report(error, capacity, @"Invalid arguments to emlx_prim_exec");
            return false;
        }
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        EmlxPrimState *st = prim_ensure_pipelines(linear, error, capacity);
        if (!st) return false;

        id<MTLBuffer> dummy = st->dummy_buf;
        id<MTLBuffer> stop_buf = prim_buf(bufs, n_bufs, stop_buf_idx, dummy);
        uint64_t stop_addr = (stop_buf_idx != UINT16_MAX && stop_buf != dummy)
            ? (stop_buf.gpuAddress + (uint64_t)stop_off) : 0u;

        size_t need_work = 0;
        for (size_t i = 0; i < n_ops; ++i) {
            if (ops[i].op == PrimOpLinear && ops[i].u[2] >= 4u) {
                size_t w = quant_work_bytes_needed(ops[i].u[2], ops[i].u[1], ops[i].u[0]);
                if (w > need_work) need_work = w;
            }
        }
        id<MTLBuffer> work_buf = need_work ? quant_ensure_scratch(linear, need_work) : nil;
        size_t work_bytes = work_buf ? work_buf.length : 0;

        id<MTLCommandBuffer> cmd = sync_command_buffer(linear->queue);
        id<MTLComputeCommandEncoder> enc =
            cmd ? [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : nil;
        if (!enc) {
            report(error, capacity, @"Could not create concurrent Metal compute encoder");
            return false;
        }
        if (slabs && n_slabs > 0) use_void_resources(enc, slabs, n_slabs);

        bool work_busy = false;
        for (size_t i = 0; i < n_ops; ++i) {
            const PrimOp *op = &ops[i];
            const uint32_t *u = op->u;
            const float *f = op->f;
            switch ((PrimOpCode)op->op) {
                case PrimOpBarrier:
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    work_busy = false;
                    break;
                case PrimOpRmsNorm: {
                    struct { uint32_t a[6]; float b[2]; } p = { {u[0],u[1],u[2],u[3],u[4],u[5]}, {f[0],f[1]} };
                    uint32_t tg = u[1] <= 32u ? 32u : (u[1] <= 64u ? 64u : (u[1] <= 128u ? 128u : 256u));
                    prim_bind_and_dispatch(enc, st->pso[PrimPsoRmsNorm], &p, sizeof(p), bufs, n_bufs, dummy,
                                           op, 6, stop_buf, stop_off, MTLSizeMake(u[0], 1, 1), MTLSizeMake(tg, 1, 1));
                    break;
                }
                case PrimOpVec: {
                    if (u[0] == 0u) break;
                    struct { uint32_t a[3]; float b[2]; uint32_t pad; } p = { {u[0],u[1],u[2]}, {f[0],f[1]}, 0u };
                    prim_bind_and_dispatch(enc, st->pso[PrimPsoVecOp], &p, sizeof(p), bufs, n_bufs, dummy,
                                           op, 6, stop_buf, stop_off, MTLSizeMake((u[0] + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
                    break;
                }
                case PrimOpL2Clip: {
                    struct { uint32_t a[6]; float b[3]; uint32_t pad; } p = { {u[0],u[1],u[2],u[3],u[4],u[5]}, {f[0],f[1],f[2]}, 0u };
                    uint32_t tg = u[2] <= 32u ? 32u : (u[2] <= 64u ? 64u : 128u);
                    prim_bind_and_dispatch(enc, st->pso[PrimPsoL2Clip], &p, sizeof(p), bufs, n_bufs, dummy,
                                           op, 2, stop_buf, stop_off, MTLSizeMake(u[1], u[0], 1), MTLSizeMake(tg, 1, 1));
                    break;
                }
                case PrimOpRopeNeoX: {
                    struct { uint32_t a[5]; float b; } p = { {u[0],u[1],u[2],u[3],u[4]}, f[0] };
                    uint32_t hd2 = u[2] >> 1, tg = hd2 <= 32u ? 32u : (hd2 <= 64u ? 64u : 128u);
                    prim_bind_and_dispatch(enc, st->pso[PrimPsoRopeNeoX], &p, sizeof(p), bufs, n_bufs, dummy,
                                           op, 1, stop_buf, stop_off, MTLSizeMake(u[1], u[0], 1), MTLSizeMake(tg, 1, 1));
                    break;
                }
                case PrimOpCausalConv1d: {
                    uint32_t p[8] = {u[0],u[1],u[2],u[3],u[4],u[5],u[6],u[7]};
                    prim_bind_and_dispatch(enc, st->pso[PrimPsoCausalConv1d], p, sizeof(p), bufs, n_bufs, dummy,
                                           op, 4, stop_buf, stop_off, MTLSizeMake((u[1] + 127u) / 128u, 1, 1), MTLSizeMake(128, 1, 1));
                    break;
                }
                case PrimOpBlockAttnRes: {
                    struct { uint32_t a[6]; float b; uint32_t pad; } p = { {u[0],u[1],u[2],u[3],u[4],u[5]}, f[0], 0u };
                    uint32_t tg = u[1] <= 64u ? 64u : (u[1] <= 128u ? 128u : 256u);
                    prim_bind_and_dispatch(enc, st->pso[PrimPsoBlockAttnRes], &p, sizeof(p), bufs, n_bufs, dummy,
                                           op, 4, stop_buf, stop_off, MTLSizeMake(u[0], 1, 1), MTLSizeMake(tg, 1, 1));
                    break;
                }
                case PrimOpKvWrite: {
                    struct { uint32_t a[13]; float b; } p = { {u[0],u[1],u[2],u[3],u[4],u[5],u[6],u[7],u[8],u[9],u[10],u[11],0u}, f[0] };
                    uint32_t tg = u[3] <= 32u ? 32u : (u[3] <= 64u ? 64u : 128u);
                    prim_bind_and_dispatch(enc, st->pso[PrimPsoKvWrite], &p, sizeof(p), bufs, n_bufs, dummy,
                                           op, 3, stop_buf, stop_off, MTLSizeMake(u[2], u[0], 1), MTLSizeMake(tg, 1, 1));
                    break;
                }
                case PrimOpGqaAttn: {
                    struct { uint32_t a[13]; float b; } p = { {u[0],u[1],u[2],u[3],u[4],u[5],u[6],u[7],u[8],u[9],u[10],u[11],u[12]}, f[0] };
                    prim_bind_and_dispatch(enc, st->pso[PrimPsoGqaAttn], &p, sizeof(p), bufs, n_bufs, dummy,
                                           op, 7, stop_buf, stop_off, MTLSizeMake(u[1], u[0], 1), MTLSizeMake(128, 1, 1));
                    break;
                }
                case PrimOpLinear: {
                    id<MTLBuffer> wb = (__bridge id<MTLBuffer>)op->w0;
                    if (!wb) {
                        [enc endEncoding];
                        report(error, capacity, @"PrimOpLinear missing packed weight buffer");
                        return false;
                    }
                    if (work_buf && work_busy && u[2] >= 4u) {
                        id<MTLResource> wr = work_buf;
                        [enc memoryBarrierWithResources:&wr count:1];
                    }
                    bool ok = encode_quant_matmul_ex(
                        linear, enc, u[3], u[4], u[5],
                        prim_buf(bufs, n_bufs, op->b[0], dummy), op->o[0], wb, op->wo0,
                        prim_buf(bufs, n_bufs, op->b[1], dummy), op->o[1],
                        u[0], u[1], u[2], f[0], work_buf, 0, work_bytes, 0u, stop_addr, 0.0f);
                    if (work_buf && u[2] >= 4u) work_busy = true;
                    if (!ok) {
                        [enc endEncoding];
                        report(error, capacity, @"PrimOpLinear encode_quant_matmul_ex failed");
                        return false;
                    }
                    break;
                }
                case PrimOpRouterTopK: {
                    struct { uint32_t a[5]; float b; } p = { {u[0],u[1],u[2],u[3],u[4]}, f[0] };
                    prim_bind_and_dispatch(enc, st->pso[PrimPsoRouterTopK], &p, sizeof(p), bufs, n_bufs, dummy,
                                           op, 7, stop_buf, stop_off, MTLSizeMake(u[0], 1, 1), MTLSizeMake(256, 1, 1));
                    break;
                }
                case PrimOpMoeW13Act:
                case PrimOpMoeW2Combine: {
                    bool is_w2 = (op->op == PrimOpMoeW2Combine);
                    id<MTLComputePipelineState> pso = prim_moe_pso(st, u[6], is_w2);
                    if (!pso) {
                        [enc endEncoding];
                        report(error, capacity, @"Unsupported quant format for MoE primitive");
                        return false;
                    }
                    struct { uint32_t a[10]; float b[4]; } p = {
                        {u[0],u[1],u[2],u[3],u[4],u[5],u[7],u[8],u[9],0u},
                        {f[0],f[1],f[2],f[3]}
                    };
                    uint32_t nsgs = u[3] <= 64u ? 1u : 4u;
                    MTLSize grid = is_w2 ? MTLSizeMake(u[2], u[0], 1) : MTLSizeMake((u[3] + nsgs * 2u - 1u) / (nsgs * 2u), u[0] * u[1], 1);
                    MTLSize tg = is_w2 ? MTLSizeMake(u[1] * 32u, 1, 1) : MTLSizeMake(nsgs * 32u, 1, 1);
                    prim_bind_and_dispatch(enc, pso, &p, sizeof(p), bufs, n_bufs, dummy,
                                           op, is_w2 ? 4 : 8, stop_buf, stop_off, grid, tg);
                    break;
                }
                case PrimOpGreedyArgmax: {
                    uint32_t vocab = u[0], tiles = (vocab + 511u) / 512u;
                    [enc setComputePipelineState:st->pso[PrimPsoGreedyTiles]];
                    [enc setBuffer:prim_buf(bufs, n_bufs, op->b[0], dummy) offset:op->o[0] atIndex:0];
                    [enc setBuffer:prim_buf(bufs, n_bufs, op->b[1], dummy) offset:op->o[1] atIndex:1];
                    [enc setBytes:&vocab length:sizeof(vocab) atIndex:2];
                    [enc setBuffer:stop_buf offset:stop_off atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(tiles, u[1], 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    break;
                }
                case PrimOpLoraAdd: {
                    struct { uint32_t a[5]; float b; } p = { {u[0],u[1],u[2],u[3],u[4]}, f[0] };
                    id<MTLBuffer> tmp_b = prim_buf(bufs, n_bufs, op->b[3], dummy);
                    uint32_t tg_a = u[1] <= 32u ? 32u : (u[1] <= 64u ? 64u : 128u);
                    [enc setComputePipelineState:st->pso[PrimPsoLoraA]];
                    [enc setBytes:&p length:sizeof(p) atIndex:0];
                    [enc setBuffer:prim_buf(bufs, n_bufs, op->b[0], dummy) offset:op->o[0] atIndex:1];
                    [enc setBuffer:prim_buf(bufs, n_bufs, op->b[1], dummy) offset:op->o[1] atIndex:2];
                    [enc setBuffer:tmp_b offset:op->o[3] atIndex:3];
                    [enc setBuffer:stop_buf offset:stop_off atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(u[3], u[0], 1) threadsPerThreadgroup:MTLSizeMake(tg_a, 1, 1)];
                    id<MTLResource> tr = tmp_b;
                    [enc memoryBarrierWithResources:&tr count:1];
                    [enc setComputePipelineState:st->pso[PrimPsoLoraBAdd]];
                    [enc setBytes:&p length:sizeof(p) atIndex:0];
                    [enc setBuffer:tmp_b offset:op->o[3] atIndex:1];
                    [enc setBuffer:prim_buf(bufs, n_bufs, op->b[2], dummy) offset:op->o[2] atIndex:2];
                    [enc setBuffer:prim_buf(bufs, n_bufs, op->b[4], dummy) offset:op->o[4] atIndex:3];
                    [enc setBuffer:stop_buf offset:stop_off atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((u[2] + 3u) / 4u, u[0], 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    break;
                }
                case PrimOpMoeLoraA: {
                    struct { uint32_t a[6]; } p = { {u[0],u[1],u[2],u[3],u[4],0u} };
                    uint32_t n_rows = ((u[4] & 1u) && !(u[4] & 2u)) ? u[0] : (u[0] * u[1]);
                    uint32_t tg = u[2] <= 32u ? 32u : (u[2] <= 64u ? 64u : 128u);
                    prim_bind_and_dispatch(enc, st->pso[PrimPsoMoeLoraA], &p, sizeof(p), bufs, n_bufs, dummy,
                                           op, 4, stop_buf, stop_off, MTLSizeMake(u[3], n_rows, 1), MTLSizeMake(tg, 1, 1));
                    break;
                }
                case PrimOpMoeLoraW2Add: {
                    struct { uint32_t a[6]; float b; uint32_t pad; } p = { {u[0],u[1],u[2],u[3],u[4],u[5]}, f[0], 0u };
                    prim_bind_and_dispatch(enc, st->pso[PrimPsoMoeLoraW2Add], &p, sizeof(p), bufs, n_bufs, dummy,
                                           op, 5, stop_buf, stop_off, MTLSizeMake((u[2] + 3u) / 4u, u[0], 1), MTLSizeMake(128, 1, 1));
                    break;
                }
                default:
                    [enc endEncoding];
                    report(error, capacity, @"Unknown PrimOpCode in emlx_prim_exec");
                    return false;
            }
        }

        [enc endEncoding];
        [cmd commit];
        ++linear->waits;
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            report(error, capacity, cmd.error.localizedDescription ?: @"Primitive command buffer failed");
            return false;
        }
        return true;
    }
}
