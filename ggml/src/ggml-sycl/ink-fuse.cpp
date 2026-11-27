// [a770] Fusions for the Inkling 2 decode/prefill graphs (src/models/inkling2.cpp, build_moe_ffn): chains of small
// element-wise ops that each cost a kernel launch on DG2. Each matcher checks the exact op sequence, the edges and
// that the intermediates are not used outside the chain; on any mismatch it returns -1 and the graph runs unfused.
//
// GGML_SYCL_INK_FUSE (bit mask, default all but 32: the one-work-group depth mix is slower than the unfused ops in a SYCL graph): 1 SITU, 2 expert scale, 4 expert sum, 8 router, 16 loop control,
// 32 depth mix, 64 short conv, 128 clip, 256 loop control input, 512 whole loop control, 4096 relative-bias table - sink,
// 8192 depth mix of prompt batches only (16+ tokens), 16384 SITU computed by the next NVFP4 expert mat-vec,
// 32768 gate_up + scale + SITU in the prompt grouped GEMM, 65536 short convolution with input-dependent taps

#include "ink-fuse.hpp"
#include "ink-chain.hpp"
#include "nvfp4-mmvq.hpp"
#include "fused-gemm-esimd.hpp"
#include "common.hpp"
#include "ggml-impl.h"

#include <cmath>
#include <vector>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

// [a770] kernel properties: built for 256 registers, like the chain kernels next to it
static auto ink_grf256() {
    return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<256> };
}

static bool ink_is_view(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_VIEW ||
           t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

// the compute nodes from index i on (views skipped), at most n; returns how many were found
static int ink_collect(const ggml_cgraph * g, int i, int n, int * idx) {
    int k = 0;
    for (int j = i; j < g->n_nodes && k < n; ++j) {
        if (!ink_is_view(g->nodes[j])) {
            idx[k++] = j;
        }
    }
    return k;
}

static bool ink_is_unary(const ggml_tensor * t, ggml_unary_op u) {
    return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == u;
}

static float ink_scale_of(const ggml_tensor * t) {
    float s;
    memcpy(&s, t->op_params, sizeof(float));
    return s;
}

static float ink_bias_of(const ggml_tensor * t) {
    float b;
    memcpy(&b, (const float *) t->op_params + 1, sizeof(float));
    return b;
}

// tensor t (node index ti) is only used by nodes in idx[0..n)
static bool ink_uses_inside(const ggml_cgraph * g, int ti, const int * idx, int n) {
    const ggml_tensor * t    = g->nodes[ti];
    int                 uses = 0;
    for (int k = 0; k < n; ++k) {
        const ggml_tensor * c = g->nodes[idx[k]];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = c->src[s];
            if (src == t || (src && src->view_src == t)) {
                uses++;
            }
        }
    }
    return uses >= ggml_node_get_use_count(g, ti) && !(t->flags & GGML_TENSOR_FLAG_OUTPUT);
}


static bool ink_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// the output buffer of a fused kernel that reads its inputs at other indices: a pool buffer when the graph
// allocator placed the output over one of them (the intermediates the chain skips would have freed them)
struct ink_out {
    ggml_sycl_pool_alloc<char> tmp;
    ggml_tensor *              out;
    void *                     ptr;
    ink_out(ggml_backend_sycl_context & ctx, ggml_tensor * out, std::initializer_list<const ggml_tensor *> ins)
        : tmp(ctx.pool()), out(out), ptr(out->data) {
        for (const ggml_tensor * in : ins) {
            if (in && ink_overlap(out, in)) {
                ptr = tmp.alloc(ggml_nbytes(out));
                break;
            }
        }
    }
    void finish(ggml_backend_sycl_context & ctx) {
        if (ptr != out->data) {
            ctx.stream()->memcpy(out->data, ptr, ggml_nbytes(out));
        }
    }
};

static int ink_mask() {
    static const int m = getenv("GGML_SYCL_INK_FUSE") ? (int) strtol(getenv("GGML_SYCL_INK_FUSE"), nullptr, 0) : 0x1ffdf;  // 0x.. too
    return m;
}

// ---------------------------------------------------------------------------------------------------------------
// 1. SITU: beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb), g and u strided views of the gate_up output
//    SCALE(g) TANH SCALE SIGMOID(g) MUL SCALE(u) TANH SCALE MUL
static int ink_fuse_situ(ggml_backend_sycl_context & ctx, ggml_cgraph * g, int i) {
    int        ix[9];
    if (ink_collect(g, i, 9, ix) != 9) {
        return -1;
    }
    ggml_tensor * n[9];
    for (int k = 0; k < 9; ++k) {
        n[k] = g->nodes[ix[k]];
    }
    const ggml_tensor * gate = n[0]->src[0];
    const ggml_tensor * up   = n[5]->src[0];
    if (n[0]->op != GGML_OP_SCALE || !ink_is_unary(n[1], GGML_UNARY_OP_TANH) || n[2]->op != GGML_OP_SCALE ||
        !ink_is_unary(n[3], GGML_UNARY_OP_SIGMOID) || n[4]->op != GGML_OP_MUL || n[5]->op != GGML_OP_SCALE ||
        !ink_is_unary(n[6], GGML_UNARY_OP_TANH) || n[7]->op != GGML_OP_SCALE || n[8]->op != GGML_OP_MUL) {
        return -1;
    }
    if (n[1]->src[0] != n[0] || n[2]->src[0] != n[1] || n[3]->src[0] != gate || n[4]->src[0] != n[2] ||
        n[4]->src[1] != n[3] || n[6]->src[0] != n[5] || n[7]->src[0] != n[6] || n[8]->src[0] != n[4] ||
        n[8]->src[1] != n[7]) {
        return -1;
    }
    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || !ggml_are_same_shape(gate, up) ||
        !ggml_are_same_shape(gate, n[8]) || !ggml_is_contiguous(n[8]) || gate->nb[0] != 4 || up->nb[0] != 4 ||
        ink_bias_of(n[0]) != 0.0f || ink_bias_of(n[2]) != 0.0f || ink_bias_of(n[5]) != 0.0f || ink_bias_of(n[7]) != 0.0f) {
        return -1;
    }
    for (int k = 0; k < 8; ++k) {
        if (!ink_uses_inside(g, ix[k], ix, 9)) {
            return -1;
        }
    }
    const float ib = ink_scale_of(n[0]), b = ink_scale_of(n[2]), il = ink_scale_of(n[5]), l = ink_scale_of(n[7]);

    ink_out       o(ctx, n[8], { gate, up });
    const float * gp = (const float *) gate->data;
    const float * up_ = (const float *) up->data;
    float *       dp = (float *) o.ptr;
    const int64_t ne0 = gate->ne[0], ne1 = gate->ne[1], ne2 = gate->ne[2];
    const int64_t gs1 = gate->nb[1] / 4, gs2 = gate->nb[2] / 4, us1 = up->nb[1] / 4, us2 = up->nb[2] / 4;
    const int64_t nel = ne0 * ne1 * ne2 * gate->ne[3];
    GGML_ASSERT(gate->ne[3] == 1);
    ctx.stream()->parallel_for(sycl::range<1>(nel), [=](sycl::id<1> id) {
        const int64_t e  = id[0];
        const int64_t i0 = (int) e % (int) ne0;  // 32-bit: 64-bit division is emulated
        const int64_t r  = (int) e / (int) ne0;
        const int64_t i1 = (int) r % (int) ne1;
        const int64_t i2 = (int) r / (int) ne1;
        const float   x  = gp[i0 + i1 * gs1 + i2 * gs2];
        const float   y  = up_[i0 + i1 * us1 + i2 * us2];
        const float   sg = 1.0f / (1.0f + sycl::native::exp(-x));
        dp[e]            = (b * sycl::tanh(x * ib)) * sg * (l * sycl::tanh(y * il));
    });
    o.finish(ctx);
    return ix[8];
}

// ---------------------------------------------------------------------------------------------------------------
// 2. expert scale: REPEAT(scale[n_expert]) GET_ROWS(., ids) MUL(mm, .) -> out = mm * scale[ids]
static int ink_fuse_expert_scale(ggml_backend_sycl_context & ctx, ggml_cgraph * g, int i) {
    int ix[3];
    if (ink_collect(g, i, 3, ix) != 3) {
        return -1;
    }
    ggml_tensor * rep = g->nodes[ix[0]];
    ggml_tensor * gr  = g->nodes[ix[1]];
    ggml_tensor * mul = g->nodes[ix[2]];
    if (rep->op != GGML_OP_REPEAT || gr->op != GGML_OP_GET_ROWS || mul->op != GGML_OP_MUL) {
        return -1;
    }
    const ggml_tensor * scale = rep->src[0];
    const ggml_tensor * ids   = gr->src[1];
    const ggml_tensor * mm    = mul->src[0];
    if (gr->src[0] != rep || mul->src[1] != gr || scale->type != GGML_TYPE_F32 || ggml_nelements(scale) != rep->ne[1] ||
        rep->ne[0] != 1 || ids->type != GGML_TYPE_I32 || mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) ||
        !ggml_is_contiguous(mul) || !ggml_is_contiguous(scale) || gr->ne[0] != 1 || gr->ne[1] != mm->ne[1] ||
        gr->ne[2] != mm->ne[2] || mm->ne[3] != 1 || ids->ne[0] != mm->ne[1] || ids->ne[1] != mm->ne[2]) {
        return -1;
    }
    if (!ink_uses_inside(g, ix[0], ix, 3) || !ink_uses_inside(g, ix[1], ix, 3)) {
        return -1;
    }
    ink_out         o(ctx, mul, { scale, ids });
    const float *   sp  = (const float *) scale->data;
    const char *    ip  = (const char *) ids->data;
    const float *   mp  = (const float *) mm->data;
    float *         dp  = (float *) o.ptr;
    const int64_t   ne0 = mm->ne[0], ne1 = mm->ne[1];
    const int64_t   in0 = ids->nb[0], in1 = ids->nb[1];
    const int64_t   nel = ggml_nelements(mm);
    ctx.stream()->parallel_for(sycl::range<1>(nel), [=](sycl::id<1> id) {
        const int64_t r  = (int) id[0] / (int) ne0;
        const int64_t e  = (int) r % (int) ne1;
        const int64_t t  = (int) r / (int) ne1;
        const int32_t ex = *(const int32_t *) (ip + e * in0 + t * in1);
        dp[id[0]]        = mp[id[0]] * sp[ex];
    });
    o.finish(ctx);
    return ix[2];
}

// ---------------------------------------------------------------------------------------------------------------
// 3. expert sum: MUL(down[n_embd, n_used, n_tok], w[1, n_used, n_tok]) then ADD(view e0, view e1), ADD(., view e2)...
static int ink_fuse_expert_sum(ggml_backend_sycl_context & ctx, ggml_cgraph * g, int i) {
    ggml_tensor * mul = g->nodes[i];
    if (mul->op != GGML_OP_MUL) {
        return -1;
    }
    const ggml_tensor * down = mul->src[0];
    const ggml_tensor * w    = mul->src[1];
    const int64_t       nu   = down->ne[1];
    if (nu < 2 || nu > 32 || w->ne[0] != 1 || w->ne[1] != nu || w->ne[2] != down->ne[2] || down->type != GGML_TYPE_F32 ||
        w->type != GGML_TYPE_F32 || !ggml_is_contiguous(down) || !ggml_is_contiguous(w) || down->ne[3] != 1) {
        return -1;
    }
    int ix[33];
    ix[0] = i;
    if (ink_collect(g, i + 1, (int) nu - 1, ix + 1) != nu - 1) {
        return -1;
    }
    auto slice_of = [&](const ggml_tensor * v) -> int64_t {
        if (v->op != GGML_OP_VIEW || v->view_src != mul || v->ne[0] != down->ne[0] || v->ne[1] != down->ne[2]) {
            return -1;
        }
        return v->view_offs % mul->nb[1] == 0 ? (int64_t) (v->view_offs / mul->nb[1]) : -1;
    };
    for (int k = 1; k < nu; ++k) {
        const ggml_tensor * a = g->nodes[ix[k]];
        if (a->op != GGML_OP_ADD || !ggml_is_contiguous(a)) {
            return -1;
        }
        if (k == 1) {
            if (slice_of(a->src[0]) != 0 || slice_of(a->src[1]) != 1) {
                return -1;
            }
        } else if (a->src[0] != g->nodes[ix[k - 1]] || slice_of(a->src[1]) != k) {
            return -1;
        }
    }
    for (int k = 0; k + 1 < nu; ++k) {
        if (!ink_uses_inside(g, ix[k], ix, (int) nu)) {
            return -1;
        }
    }
    ggml_tensor * out = g->nodes[ix[nu - 1]];
    ink_out       o(ctx, out, { down, w });
    const float * dp  = (const float *) down->data;
    const float * wp  = (const float *) w->data;
    float *       op  = (float *) o.ptr;
    const int64_t ne0 = down->ne[0], nt = down->ne[2];
    const int     n_u = (int) nu;
    ctx.stream()->parallel_for(sycl::range<1>(ne0 * nt), [=](sycl::id<1> id) {
        const int64_t d = (int) id[0] % (int) ne0;
        const int64_t t = (int) id[0] / (int) ne0;
        float         s = 0.0f;
        for (int e = 0; e < n_u; ++e) {
            s += dp[(t * n_u + e) * ne0 + d] * wp[t * n_u + e];
        }
        op[id[0]] = s;
    });
    o.finish(ctx);
    return ix[nu - 1];
}

// the expert scale REPEAT(scale[n_expert]) GET_ROWS(., ids) MUL(mm, .) at nodes ix[0..2]
struct ink_escale {
    const ggml_tensor * scale, * ids, * mm;
    ggml_tensor *       mul;
};
static bool ink_match_escale(const ggml_cgraph * g, const int * ix, ink_escale & E) {
    ggml_tensor * rep = g->nodes[ix[0]];
    ggml_tensor * gr  = g->nodes[ix[1]];
    ggml_tensor * mul = g->nodes[ix[2]];
    if (rep->op != GGML_OP_REPEAT || gr->op != GGML_OP_GET_ROWS || mul->op != GGML_OP_MUL) {
        return false;
    }
    const ggml_tensor * scale = rep->src[0];
    const ggml_tensor * ids   = gr->src[1];
    const ggml_tensor * mm    = mul->src[0];
    if (gr->src[0] != rep || mul->src[1] != gr || scale->type != GGML_TYPE_F32 || ggml_nelements(scale) != rep->ne[1] ||
        rep->ne[0] != 1 || ids->type != GGML_TYPE_I32 || mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) ||
        !ggml_is_contiguous(mul) || !ggml_is_contiguous(scale) || gr->ne[0] != 1 || gr->ne[1] != mm->ne[1] ||
        gr->ne[2] != mm->ne[2] || mm->ne[3] != 1 || ids->ne[0] != mm->ne[1] || ids->ne[1] != mm->ne[2]) {
        return false;
    }
    E = { scale, ids, mm, mul };
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// 2b. expert scale + SITU: the 3 nodes of 2. then the 9 of 1. on the two halves of the scaled gate_up
static int ink_fuse_scale_situ(ggml_backend_sycl_context & ctx, ggml_cgraph * g, int i) {
    int ix[12];
    if (ink_collect(g, i, 12, ix) != 12) {
        return -1;
    }
    ink_escale E;
    if (!ink_match_escale(g, ix, E)) {
        return -1;
    }
    ggml_tensor * n[9];
    for (int k = 0; k < 9; ++k) {
        n[k] = g->nodes[ix[3 + k]];
    }
    const ggml_tensor * gate = n[0]->src[0];
    const ggml_tensor * up   = n[5]->src[0];
    if (n[0]->op != GGML_OP_SCALE || !ink_is_unary(n[1], GGML_UNARY_OP_TANH) || n[2]->op != GGML_OP_SCALE ||
        !ink_is_unary(n[3], GGML_UNARY_OP_SIGMOID) || n[4]->op != GGML_OP_MUL || n[5]->op != GGML_OP_SCALE ||
        !ink_is_unary(n[6], GGML_UNARY_OP_TANH) || n[7]->op != GGML_OP_SCALE || n[8]->op != GGML_OP_MUL) {
        return -1;
    }
    if (n[1]->src[0] != n[0] || n[2]->src[0] != n[1] || n[3]->src[0] != gate || n[4]->src[0] != n[2] ||
        n[4]->src[1] != n[3] || n[6]->src[0] != n[5] || n[7]->src[0] != n[6] || n[8]->src[0] != n[4] ||
        n[8]->src[1] != n[7]) {
        return -1;
    }
    if (gate->view_src != E.mul || up->view_src != E.mul || gate->type != GGML_TYPE_F32 || !ggml_are_same_shape(gate, up) ||
        !ggml_are_same_shape(gate, n[8]) || !ggml_is_contiguous(n[8]) || gate->nb[0] != 4 || up->nb[0] != 4 ||
        gate->ne[1] != E.mm->ne[1] || gate->ne[2] != E.mm->ne[2] || gate->ne[3] != 1 || gate->nb[1] != E.mul->nb[1] ||
        gate->nb[2] != E.mul->nb[2] || up->nb[1] != E.mul->nb[1] || up->nb[2] != E.mul->nb[2] ||
        ink_bias_of(n[0]) != 0.0f || ink_bias_of(n[2]) != 0.0f || ink_bias_of(n[5]) != 0.0f || ink_bias_of(n[7]) != 0.0f) {
        return -1;
    }
    for (int k = 0; k < 11; ++k) {
        if (!ink_uses_inside(g, ix[k], ix, 12)) {
            return -1;
        }
    }
    const float ib = ink_scale_of(n[0]), b = ink_scale_of(n[2]), il = ink_scale_of(n[5]), l = ink_scale_of(n[7]);

    {   // the next node an NVFP4 expert mat-vec of the result alone: it computes the SITU itself (GGML_SYCL_INK_FUSE bit 16384)
        int ix2[13];
        if ((ink_mask() & 16384) && ink_collect(g, i, 13, ix2) == 13 && ggml_node_get_use_count(g, ix[11]) == 1 &&
            !(n[8]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            const ggml_tensor * mm2 = g->nodes[ix2[12]];
            // a chain kernel took its pointers at the start of the compute: the result cannot move any more
            bool chain_reads = false;
            for (int q = ix2[12] + 1; q < g->n_nodes && q < ix2[12] + 24; ++q) {
                chain_reads = chain_reads || ggml_sycl_chain_role(g, q) != 0;
            }
            if (mm2->op == GGML_OP_MUL_MAT_ID && mm2->src[1] == n[8] && mm2->src[0]->type == GGML_TYPE_NVFP4 &&
                mm2->src[0]->ne[0] == gate->ne[0] && (gate->ne[0] == 1152 || gate->ne[0] == 2304) && gate->ne[2] <= 8 &&
                !ink_overlap(mm2, E.ids) && !ink_overlap(mm2, E.scale) && !ink_overlap(n[8], E.mm) && mm2->src[2] == E.ids &&
                ggml_is_contiguous(mm2) && !(mm2->flags & GGML_TENSOR_FLAG_OUTPUT) && !mm2->view_src &&
                !(chain_reads && ink_overlap(mm2, E.mm))) {
                if (ink_overlap(mm2, E.mm)) {
                    // the allocator put the mat-vec's result over the gate_up output it now reads: the result (and
                    // its views) to a buffer of its own until the end of the graph compute (the buffers stay: a
                    // recorded SYCL graph keeps the pointers)
                    static std::vector<std::pair<char *, size_t>> bufs;
                    const size_t k = g_ink_situ.n_moved++;
                    if (bufs.size() <= k) {
                        bufs.resize(k + 1, { nullptr, 0 });
                    }
                    if (bufs[k].second < ggml_nbytes(mm2)) {
                        if (bufs[k].first) {
                            return -1;  // grown: an older recorded graph may still use it, run unfused
                        }
                        bufs[k] = { (char *) sycl::malloc_device(ggml_nbytes(mm2) + 256, *ctx.stream()), ggml_nbytes(mm2) + 256 };
                    }
                    char * const    old   = (char *) mm2->data;
                    const ptrdiff_t delta = bufs[k].first - old;
                    for (int q = ix2[12]; q < g->n_nodes; ++q) {
                        ggml_tensor * t = g->nodes[q];
                        if (t->view_src == mm2) {
                            g_ink_situ.undo.push_back({ t, t->data });
                            t->data = (char *) t->data + delta;
                        }
                    }
                    g_ink_situ.undo.push_back({ (ggml_tensor *) mm2, mm2->data });
                    ((ggml_tensor *) mm2)->data = bufs[k].first;
                }
                ggml_sycl_ink_situ & P = g_ink_situ;
                P.active = true;
                P.out    = n[8];
                P.gate   = (const float *) E.mm->data + ((const char *) gate->data - (const char *) E.mul->data) / 4;
                P.up     = (const float *) E.mm->data + ((const char *) up->data - (const char *) E.mul->data) / 4;
                P.s1 = gate->nb[1] / 4; P.s2 = gate->nb[2] / 4;
                P.scale = (const float *) E.scale->data;
                P.ids   = (const char *) E.ids->data;
                P.in0 = E.ids->nb[0]; P.in1 = E.ids->nb[1];
                P.ib = ib; P.b = b; P.il = il; P.l = l;
                P.ne0 = gate->ne[0]; P.ne1 = gate->ne[1]; P.ne2 = gate->ne[2];
                return ix[11];
            }
        }
    }

    ink_out         o(ctx, n[8], { E.mm, E.scale, E.ids });
    const float *   sp  = (const float *) E.scale->data;
    const char *    ip  = (const char *) E.ids->data;
    const float *   gp  = (const float *) E.mm->data + ((const char *) gate->data - (const char *) E.mul->data) / 4;
    const float *   up_ = (const float *) E.mm->data + ((const char *) up->data - (const char *) E.mul->data) / 4;
    float *         dp  = (float *) o.ptr;
    const int64_t   ne0 = gate->ne[0], ne1 = gate->ne[1], ne2 = gate->ne[2];
    const int64_t   s1 = gate->nb[1] / 4, s2 = gate->nb[2] / 4;
    const int64_t   in0 = E.ids->nb[0], in1 = E.ids->nb[1];
    ctx.stream()->parallel_for(sycl::range<1>(ne0 * ne1 * ne2), [=](sycl::id<1> id) {
        const int64_t e  = id[0];
        const int64_t i0 = (int) e % (int) ne0;  // 32-bit: 64-bit division is emulated
        const int64_t r  = (int) e / (int) ne0;
        const int64_t i1 = (int) r % (int) ne1;
        const int64_t i2 = (int) r / (int) ne1;
        const float   sc = sp[*(const int32_t *) (ip + i1 * in0 + i2 * in1)];
        const float   x  = gp[i0 + i1 * s1 + i2 * s2] * sc;
        const float   y  = up_[i0 + i1 * s1 + i2 * s2] * sc;
        const float   sg = 1.0f / (1.0f + sycl::native::exp(-x));
        dp[e]            = (b * sycl::tanh(x * ib)) * sg * (l * sycl::tanh(y * il));
    });
    o.finish(ctx);
    return ix[11];
}

ggml_sycl_ink_situ g_ink_situ;

void ggml_sycl_ink_situ_end() {
    ggml_sycl_ink_situ & P = g_ink_situ;
    for (auto it = P.undo.rbegin(); it != P.undo.rend(); ++it) {
        it->first->data = it->second;
    }
    P.undo.clear();
    P.n_moved = 0;
}

void ggml_sycl_ink_situ_flush(ggml_backend_sycl_context & ctx) {
    ggml_sycl_ink_situ & P = g_ink_situ;
    if (!P.active) {
        return;
    }
    P.active = false;
    const float * sp = P.scale;
    const char *  ip = P.ids;
    const float * gp = P.gate, * up_ = P.up;
    float *       dp = (float *) P.out->data;  // the inputs do not overlap it: the gate_up output is not the mat-vec's
    const int64_t ne0 = P.ne0, ne1 = P.ne1, ne2 = P.ne2, s1 = P.s1, s2 = P.s2, in0 = P.in0, in1 = P.in1;
    const float   ib = P.ib, b = P.b, il = P.il, l = P.l;
    GGML_ASSERT(!((const char *) dp < (const char *) (gp + s2 * ne2) && (const char *) gp < (const char *) (dp + ne0 * ne1 * ne2)));
    ctx.stream()->parallel_for(sycl::range<1>(ne0 * ne1 * ne2), ink_grf256(), [=](sycl::id<1> id) {
        const int64_t e  = id[0];
        const int64_t i0 = (int) e % (int) ne0;
        const int64_t r  = (int) e / (int) ne0;
        const int64_t i1 = (int) r % (int) ne1;
        const int64_t i2 = (int) r / (int) ne1;
        const float   sc = sp[*(const int32_t *) (ip + i1 * in0 + i2 * in1)];
        const float   x  = gp[i0 + i1 * s1 + i2 * s2] * sc;
        const float   y  = up_[i0 + i1 * s1 + i2 * s2] * sc;
        const float   sg = 1.0f / (1.0f + sycl::native::exp(-x));
        dp[e]            = (b * sycl::tanh(x * ib)) * sg * (l * sycl::tanh(y * il));
    });
}

// ---------------------------------------------------------------------------------------------------------------
// 3b. expert scale + expert sum: the 3 nodes of 2. then MUL(., w) and the ADDs of 3.
static int ink_match_scale_sum(const ggml_cgraph * g, int i, int * ix, ink_escale & E, const ggml_tensor *& w, int64_t & nu_out) {
    int ix3[4];
    if (ink_collect(g, i, 4, ix3) != 4) {
        return -1;
    }
    if (!ink_match_escale(g, ix3, E)) {
        return -1;
    }
    ggml_tensor * mul = g->nodes[ix3[3]];
    if (mul->op != GGML_OP_MUL || mul->src[0] != E.mul) {
        return -1;
    }
    const ggml_tensor * down = E.mul;
    w                        = mul->src[1];
    const int64_t       nu   = down->ne[1];
    if (nu < 2 || nu > 32 || w->ne[0] != 1 || w->ne[1] != nu || w->ne[2] != down->ne[2] || w->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(mul) || !ggml_are_same_shape(mul, down)) {
        return -1;
    }
    if (ink_collect(g, i, 3 + (int) nu, ix) != 3 + nu) {
        return -1;
    }
    auto slice_of = [&](const ggml_tensor * v) -> int64_t {
        if (v->op != GGML_OP_VIEW || v->view_src != mul || v->ne[0] != down->ne[0] || v->ne[1] != down->ne[2]) {
            return -1;
        }
        return v->view_offs % mul->nb[1] == 0 ? (int64_t) (v->view_offs / mul->nb[1]) : -1;
    };
    for (int k = 1; k < nu; ++k) {
        const ggml_tensor * a = g->nodes[ix[3 + k]];
        if (a->op != GGML_OP_ADD || !ggml_is_contiguous(a)) {
            return -1;
        }
        if (k == 1) {
            if (slice_of(a->src[0]) != 0 || slice_of(a->src[1]) != 1) {
                return -1;
            }
        } else if (a->src[0] != g->nodes[ix[3 + k - 1]] || slice_of(a->src[1]) != k) {
            return -1;
        }
    }
    for (int k = 0; k + 1 < 3 + nu; ++k) {
        if (!ink_uses_inside(g, ix[k], ix, 3 + (int) nu)) {
            return -1;
        }
    }
    nu_out = nu;
    return ix[3 + nu - 1];
}

bool ggml_sycl_ink_scale_sum_match(const ggml_cgraph * g, int i, int * idx, int * n_idx, const ggml_tensor ** t) {
    ink_escale          E;
    const ggml_tensor * w  = nullptr;
    int64_t             nu = 0;
    if (g->nodes[i]->op != GGML_OP_REPEAT || ink_match_scale_sum(g, i, idx, E, w, nu) < 0) {
        return false;
    }
    *n_idx = 3 + (int) nu;
    t[0]   = E.mm;
    t[1]   = w;
    t[2]   = E.scale;
    t[3]   = E.ids;
    t[4]   = g->nodes[idx[3 + nu - 1]];
    return true;
}

static int ink_fuse_scale_sum(ggml_backend_sycl_context & ctx, ggml_cgraph * g, int i) {
    int                 ix[36];
    ink_escale          E;
    const ggml_tensor * w  = nullptr;
    int64_t             nu = 0;
    if (ink_match_scale_sum(g, i, ix, E, w, nu) < 0) {
        return -1;
    }
    const ggml_tensor * down = E.mul;
    ggml_tensor *       mul  = g->nodes[ix[3]];
    (void) mul;
    ggml_tensor * out = g->nodes[ix[3 + nu - 1]];
    ink_out       o(ctx, out, { E.mm, w, E.scale, E.ids });
    const float * mp  = (const float *) E.mm->data;
    const float * wp  = (const float *) w->data;
    const float * sp  = (const float *) E.scale->data;
    const char *  ip  = (const char *) E.ids->data;
    float *       op  = (float *) o.ptr;
    const int64_t ne0 = down->ne[0], nt = down->ne[2];
    const int64_t in0 = E.ids->nb[0], in1 = E.ids->nb[1];
    const int     n_u = (int) nu;
    // between two kernels built for 256 registers (the expert mat-vec and the mix chain): the same mode, a change costs ~2 us
    ctx.stream()->parallel_for(sycl::range<1>(ne0 * nt), ink_grf256(), [=](sycl::id<1> id) {
        const int64_t d = (int) id[0] % (int) ne0;
        const int64_t t = (int) id[0] / (int) ne0;
        float         s = 0.0f;
        for (int e = 0; e < n_u; ++e) {
            s += mp[(t * n_u + e) * ne0 + d] * sp[*(const int32_t *) (ip + e * in0 + t * in1)] * wp[t * n_u + e];
        }
        op[id[0]] = s;
    });
    o.finish(ctx);
    return ix[3 + nu - 1];
}

// ---------------------------------------------------------------------------------------------------------------
// 2c. [a770] prompt batches: MUL_MAT_ID(gate_up) + expert scale + SITU (2b.) in the grouped GEMM's epilogue. The GEMM
// runs with g_ggml_sycl_gg_situ set; if the paired ESIMD kernel took it, the 12 nodes after it are done, else they
// run as usual.
static int ink_fuse_mmid_situ(ggml_backend_sycl_context & ctx, ggml_cgraph * g, int i,
                              bool (*compute)(ggml_backend_sycl_context &, ggml_tensor *)) {
    ggml_tensor * mm = g->nodes[i];
    if (!compute || mm->ne[2] < 16 || mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) || mm->ne[0] % 32 != 0) {
        return -1;
    }
    int ix[12];
    if (ink_collect(g, i + 1, 12, ix) != 12) {
        return -1;
    }
    ink_escale E;
    if (!ink_match_escale(g, ix, E) || (E.mm != mm && E.mm->view_src != mm) || E.ids != mm->src[2]) {
        return -1;
    }
    ggml_tensor * n[9];
    for (int k = 0; k < 9; ++k) {
        n[k] = g->nodes[ix[3 + k]];
    }
    const ggml_tensor * gate = n[0]->src[0];
    const ggml_tensor * up   = n[5]->src[0];
    if (n[0]->op != GGML_OP_SCALE || !ink_is_unary(n[1], GGML_UNARY_OP_TANH) || n[2]->op != GGML_OP_SCALE ||
        !ink_is_unary(n[3], GGML_UNARY_OP_SIGMOID) || n[4]->op != GGML_OP_MUL || n[5]->op != GGML_OP_SCALE ||
        !ink_is_unary(n[6], GGML_UNARY_OP_TANH) || n[7]->op != GGML_OP_SCALE || n[8]->op != GGML_OP_MUL) {
        return -1;
    }
    if (n[1]->src[0] != n[0] || n[2]->src[0] != n[1] || n[3]->src[0] != gate || n[4]->src[0] != n[2] ||
        n[4]->src[1] != n[3] || n[6]->src[0] != n[5] || n[7]->src[0] != n[6] || n[8]->src[0] != n[4] ||
        n[8]->src[1] != n[7]) {
        return -1;
    }
    const int64_t h = mm->ne[0] / 2;
    if (gate->view_src != E.mul || up->view_src != E.mul || gate->view_offs != 0 || up->view_offs != (size_t) h * 4 ||
        gate->ne[0] != h || up->ne[0] != h || gate->ne[1] != mm->ne[1] || gate->ne[2] != mm->ne[2] ||
        gate->nb[1] != E.mul->nb[1] || gate->nb[2] != E.mul->nb[2] || up->nb[1] != E.mul->nb[1] ||
        up->nb[2] != E.mul->nb[2] || !ggml_is_contiguous(n[8]) || n[8]->ne[0] != h || n[8]->ne[1] != mm->ne[1] ||
        n[8]->ne[2] != mm->ne[2] || ink_bias_of(n[0]) != 0.0f || ink_bias_of(n[2]) != 0.0f || ink_bias_of(n[5]) != 0.0f ||
        ink_bias_of(n[7]) != 0.0f || ink_overlap(n[8], E.ids) || ink_overlap(n[8], E.scale) ||
        ink_overlap(n[8], mm->src[1])) {
        return -1;
    }
    for (int k = 0; k < 11; ++k) {
        if (!ink_uses_inside(g, ix[k], ix, 12)) {
            return -1;
        }
    }
    if (ggml_node_get_use_count(g, i) != 1 + (E.mm != mm ? 0 : 0) || (mm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return -1;
    }
    ggml_sycl_gg_situ & P = g_ggml_sycl_gg_situ;
    P.on    = true;
    P.out   = (float *) n[8]->data;
    P.scale = (const float *) E.scale->data;
    P.ib = ink_scale_of(n[0]); P.b = ink_scale_of(n[2]); P.il = ink_scale_of(n[5]); P.l = ink_scale_of(n[7]);
    P.o1 = n[8]->nb[1] / 4; P.o2 = n[8]->nb[2] / 4;
    g_ggml_sycl_gg_situ_used = false;
    compute(ctx, mm);
    P = {};
    if (g_ggml_sycl_gg_situ_used) {
        g_ggml_sycl_gg_situ_used = false;
        return ix[11];
    }
    return i;  // the GEMM ran without the epilogue: the chain runs as usual from the next node
}

// ---------------------------------------------------------------------------------------------------------------
// 4. router: SIGMOID(logits) ADD(., bias) ARGSORT GET_ROWS(probs, topk) SUM_ROWS SCALE(1, eps) DIV SCALE(w_scale)
static int ink_fuse_router(ggml_backend_sycl_context & ctx, ggml_cgraph * g, int i) {
    int ix[8];
    if (ink_collect(g, i, 8, ix) != 8) {
        return -1;
    }
    ggml_tensor * n[8];
    for (int k = 0; k < 8; ++k) {
        n[k] = g->nodes[ix[k]];
    }
    if (!ink_is_unary(n[0], GGML_UNARY_OP_SIGMOID) || n[1]->op != GGML_OP_ADD || n[2]->op != GGML_OP_ARGSORT ||
        n[3]->op != GGML_OP_GET_ROWS || n[4]->op != GGML_OP_SUM_ROWS || n[5]->op != GGML_OP_SCALE ||
        n[6]->op != GGML_OP_DIV || n[7]->op != GGML_OP_SCALE) {
        return -1;
    }
    const ggml_tensor * logits = n[0]->src[0];
    const ggml_tensor * bias   = n[1]->src[1];
    const ggml_tensor * topk   = n[3]->src[1];
    const int64_t       ne_x   = logits->ne[0];
    const int64_t       nt     = logits->ne[1];
    const int64_t       nu     = topk->ne[0];
    if (n[1]->src[0] != n[0] || n[2]->src[0] != n[1] || topk->view_src != n[2] || topk->view_offs != 0 ||
        n[3]->src[0]->view_src != n[0] || n[4]->src[0]->view_src != n[3] || n[5]->src[0] != n[4] ||
        n[6]->src[0]->view_src != n[3] || n[6]->src[1] != n[5] || n[7]->src[0]->view_src != n[6]) {
        return -1;
    }
    if (ne_x != 128 || nu < 1 || nu > 16 || logits->type != GGML_TYPE_F32 || !ggml_is_contiguous(logits) ||
        bias->type != GGML_TYPE_F32 || ggml_nelements(bias) != ne_x || n[2]->ne[0] != ne_x ||
        ggml_get_op_params_i32(n[2], 0) != GGML_SORT_ORDER_DESC || !ggml_is_contiguous(n[7]) ||
        ink_scale_of(n[5]) != 1.0f || ink_bias_of(n[7]) != 0.0f) {
        return -1;
    }
    for (int k = 0; k < 7; ++k) {
        if (k == 2) {
            continue;  // the argsort output is the router ids: it is written, its other users read it
        }
        if (!ink_uses_inside(g, ix[k], ix, 8)) {
            return -1;
        }
    }
    const float   eps   = ink_bias_of(n[5]);
    const float   wsc   = ink_scale_of(n[7]);
    ink_out       oi(ctx, n[2], { logits, bias });
    ink_out       ow(ctx, n[7], { logits, bias, n[2] });
    const float * lp    = (const float *) logits->data;
    const float * bp    = (const float *) bias->data;
    int32_t *     ids   = (int32_t *) oi.ptr;
    const int64_t ids_s = n[2]->nb[1] / sizeof(int32_t);
    float *       wp    = (float *) ow.ptr;
    const int     n_u   = (int) nu;
    // one sub-group of 16 per token, 8 experts per lane
    ctx.stream()->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(nt * 16), sycl::range<1>(16)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const sycl::sub_group sg   = it.get_sub_group();
            const int             lane = it.get_local_id(0);
            const int64_t         t    = it.get_group(0);
            float                 p[8], sb[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int e = k * 16 + lane;
                p[k]        = 1.0f / (1.0f + sycl::exp(-lp[t * 128 + e]));
                sb[k]       = p[k] + bp[e];
            }
            float sum = 0.0f, wsel = 0.0f;
            for (int r = 0; r < n_u; ++r) {
                // lane-local best, then the sub-group arg-max (lowest expert index on ties)
                float bv = -INFINITY;
                int   be = 1 << 30;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (sb[k] > bv) {
                        bv = sb[k];
                        be = k * 16 + lane;
                    }
                }
                const float gv = sycl::reduce_over_group(sg, bv, sycl::maximum<float>());
                const int   ge = sycl::reduce_over_group(sg, bv == gv ? be : (1 << 30), sycl::minimum<int>());
                float       pv = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (k * 16 + lane == ge) {
                        pv    = p[k];
                        sb[k] = -INFINITY;
                    }
                }
                pv = sycl::reduce_over_group(sg, pv, sycl::plus<float>());
                sum += pv;
                if (lane == r) {
                    wsel = pv;
                }
                if (lane == 0) {
                    ids[t * ids_s + r] = ge;
                }
            }
            if (lane < n_u) {
                wp[t * n_u + lane] = wsel / (sum + eps) * wsc;
            }
        });
    oi.finish(ctx);
    ow.finish(ctx);
    return ix[7];
}

// ---------------------------------------------------------------------------------------------------------------
// 5. loop control, two in-order element-wise chains (same-index reads, so in-place outputs are safe):
//    TANH(f) MUL(., cur) SUB(cur, .)  -> cur - tanh(f)*cur
//    TANH(g) MUL(., msg) ADD(x, .)    -> x + tanh(g)*msg
static int ink_fuse_control(ggml_backend_sycl_context & ctx, ggml_cgraph * g, int i) {
    int ix[3];
    if (ink_collect(g, i, 3, ix) != 3) {
        return -1;
    }
    ggml_tensor * t = g->nodes[ix[0]];
    ggml_tensor * m = g->nodes[ix[1]];
    ggml_tensor * r = g->nodes[ix[2]];
    if (!ink_is_unary(t, GGML_UNARY_OP_TANH) || m->op != GGML_OP_MUL || m->src[0] != t) {
        return -1;
    }
    const ggml_tensor * a = t->src[0];
    const ggml_tensor * b = m->src[1];
    const ggml_tensor * x = nullptr;  // the other operand of the last op
    float               sign;
    if (r->op == GGML_OP_SUB && r->src[1] == m && r->src[0] == b) {
        x    = b;
        sign = -1.0f;
    } else if (r->op == GGML_OP_ADD && r->src[1] == m) {
        x    = r->src[0];
        sign = 1.0f;
    } else {
        return -1;
    }
    for (const ggml_tensor * u : { a, b, x, (const ggml_tensor *) r }) {
        if (u->type != GGML_TYPE_F32 || !ggml_is_contiguous(u) || ggml_nelements(u) != ggml_nelements(r)) {
            return -1;
        }
    }
    if (!ink_uses_inside(g, ix[0], ix, 3) || !ink_uses_inside(g, ix[1], ix, 3)) {
        return -1;
    }
    const float * ap = (const float *) a->data;
    const float * bp = (const float *) b->data;
    const float * xp = (const float *) x->data;
    float *       rp = (float *) r->data;
    ctx.stream()->parallel_for(sycl::range<1>(ggml_nelements(r)), [=](sycl::id<1> id) {
        rp[id[0]] = xp[id[0]] + sign * sycl::tanh(ap[id[0]]) * bp[id[0]];
    });
    return ix[2];
}


// ---------------------------------------------------------------------------------------------------------------
// 6. depth mix (inkling2 graph::mix): states = [S; rms_norm(cur)] (S: earlier normalized blocks, optional),
//    scores = softmax(states^T q / sqrt(n_embd)) over the states, out[j, :, t] = sum_i scores[i, j] states[i]
//    RMS_NORM(cur) [CONCAT(S, .)] [REPEAT(q)] MUL_MAT(states, q) SOFT_MAX CONT(transpose(states)) MUL_MAT(sm, .)
static bool ink_mix_pre() {
    static const bool v = !getenv("GGML_SYCL_INK_MIX_PRE") || atoi(getenv("GGML_SYCL_INK_MIX_PRE"));
    return v;
}
static bool ink_mix_out() {
    static const bool v = !getenv("GGML_SYCL_INK_MIX_OUT") || atoi(getenv("GGML_SYCL_INK_MIX_OUT"));
    return v;
}
static int ink_fuse_mix(ggml_backend_sycl_context & ctx, ggml_cgraph * g, int i, bool prompt_only,
                        bool (*compute)(ggml_backend_sycl_context &, ggml_tensor *)) {
    int ix[7];
    const int nf = ink_collect(g, i, 7, ix);
    if (nf < 5) {
        return -1;
    }
    int           k   = 0;
    ggml_tensor * rn  = nullptr;
    ggml_tensor * cc  = nullptr;
    // [a770] prompt batches: the norm of cur may come from an earlier node (graph::mix_stack caches it), then the
    // pattern starts at the CONCAT or the REPEAT
    bool          rn_pre = false;
    if (g->nodes[ix[0]]->op == GGML_OP_RMS_NORM) {
        rn = g->nodes[ix[k++]];
    } else if (prompt_only && ink_mix_pre() && (g->nodes[ix[0]]->op == GGML_OP_CONCAT || g->nodes[ix[0]]->op == GGML_OP_REPEAT)) {
        rn_pre = true;
    } else {
        return -1;
    }
    if (g->nodes[ix[k]]->op == GGML_OP_CONCAT) {
        cc = g->nodes[ix[k++]];
    }
    ggml_tensor * rep = nullptr;
    if (k < nf && g->nodes[ix[k]]->op == GGML_OP_REPEAT) {
        rep = g->nodes[ix[k++]];
    }
    if (k + 4 > nf) {
        return -1;
    }
    ggml_tensor * m1 = g->nodes[ix[k]];
    ggml_tensor * sm = g->nodes[ix[k + 1]];
    ggml_tensor * ct = g->nodes[ix[k + 2]];
    ggml_tensor * m2 = g->nodes[ix[k + 3]];
    const int     nn = k + 4;
    if (m1->op != GGML_OP_MUL_MAT || sm->op != GGML_OP_SOFT_MAX || ct->op != GGML_OP_CONT || m2->op != GGML_OP_MUL_MAT) {
        return -1;
    }
    if (rn_pre) {
        ggml_tensor * st = cc ? cc->src[1] : m1->src[0];
        if (st && st->op != GGML_OP_RMS_NORM && st->view_src) {
            st = st->view_src;
        }
        if (!st || st->op != GGML_OP_RMS_NORM) {
            return -1;
        }
        rn = st;
    }
    const ggml_tensor * states = cc ? cc : rn;
    // rms_norm input is cur reshaped to [n_embd, 1, n_tokens]; with a concat the norm is its src[1] (maybe a view)
    if (cc && !(cc->src[1] == rn || (cc->src[1] && cc->src[1]->view_src == rn))) {
        return -1;
    }
    if (cc && ggml_get_op_params_i32(cc, 0) != 1) {
        return -1;
    }
    if (!cc && m1->src[0] != rn && !(m1->src[0] && m1->src[0]->view_src == rn)) {
        return -1;
    }
    if (cc && m1->src[0] != cc) {
        return -1;
    }
    const ggml_tensor * q = rep ? rep->src[0] : m1->src[1];
    if (rep && m1->src[1] != rep) {
        return -1;
    }
    if (sm->src[0] != m1 || sm->src[1] != nullptr || ct->src[0]->op != GGML_OP_TRANSPOSE ||
        ct->src[0]->src[0] != states || m2->src[0] != sm || m2->src[1] != ct) {
        return -1;
    }
    const ggml_tensor * cur  = rn->src[0];
    const ggml_tensor * S    = cc ? cc->src[0] : nullptr;
    const int64_t       ne   = cur->ne[0];
    const int64_t       nt   = states->ne[2];
    const int64_t       nkb  = S ? S->ne[1] : 0;
    const int64_t       nq   = q->ne[1];
    if (prompt_only && nt < 16) {
        return -1;
    }
    float               eps, smscale, smbias;
    memcpy(&eps, rn->op_params, sizeof(float));
    memcpy(&smscale, sm->op_params, sizeof(float));
    memcpy(&smbias, (const float *) sm->op_params + 1, sizeof(float));
    if (ne % 16 != 0 || ne > 4096 || nkb + 1 > 16 || nq < 1 || nq > 4 || smbias != 0.0f ||
        cur->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 || cur->nb[0] != 4 || ggml_nelements(cur) != ne * nt ||
        (S && (S->type != GGML_TYPE_F32 || S->nb[0] != 4 || S->ne[0] != ne || S->ne[2] != nt)) ||
        q->ne[0] != ne || q->nb[0] != 4 || (q->ne[2] != 1 && q->ne[2] != nt) || m2->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(m2) || m2->ne[0] != nq || m2->ne[1] != ne || m2->ne[2] != nt) {
        return -1;
    }
    if (!ggml_is_contiguous_rows(cur) && !ggml_is_contiguous(cur)) {
        return -1;
    }
    // [a770] the norm of cur is also a block of later stacks (graph::mix_stack caches it): then it is computed by
    // its own kernel first and the fused kernel does the rest (a third of the prompt mixes ran unfused for this)
    bool rn_out = false;
    for (int j = 0; j + 1 < nn; ++j) {
        if (!ink_uses_inside(g, ix[j], ix, nn)) {
            if (j == 0 && !rn_pre && prompt_only && compute && ink_mix_out()) {
                rn_out = true;
                continue;
            }
            return -1;
        }
    }
    // [a770] prompt batches: the CONTs of graph::build_layer that take query j's row out of the mix result
    // (CONT(view [1, n_embd, T] at j of [nq, n_embd, T])) are written by the kernel instead, when they are all of the
    // result's uses and their outputs do not overlap the inputs
    float *   cdst[4] = { nullptr, nullptr, nullptr, nullptr };
    int       csel[4] = { 0, 0, 0, 0 };
    int       ncont   = 0;
    int       last    = ix[nn - 1];
    if (prompt_only) {
        int       jx[4];
        const int nj = ink_collect(g, ix[nn - 1] + 1, 4, jx);
        for (int b = 0; b < nj; ++b) {
            const ggml_tensor * c = g->nodes[jx[b]];
            const ggml_tensor * v = c->src[0];
            if (!(c->op == GGML_OP_CONT && v && v->view_src == m2 && c->type == GGML_TYPE_F32 && ggml_is_contiguous(c) &&
                  ggml_nelements(c) == ne * nt && v->ne[0] == 1 && v->ne[1] == ne && v->ne[2] == nt &&
                  v->nb[1] == m2->nb[1] && v->nb[2] == m2->nb[2] && v->view_offs % 4 == 0 && v->view_offs / 4 < (size_t) nq &&
                  !(c->flags & GGML_TENSOR_FLAG_OUTPUT))) {
                break;
            }
            bool clash = false;
            for (const ggml_tensor * in : { (const ggml_tensor *) cur, (const ggml_tensor *) rn, S, q }) {
                if (in && in->data && (const char *) c->data < (const char *) in->data + ggml_nbytes(in) &&
                    (const char *) in->data < (const char *) c->data + ggml_nbytes(c)) {
                    clash = true;
                }
            }
            if (clash) {
                break;
            }
            cdst[ncont]   = (float *) c->data;
            csel[ncont++] = (int) (v->view_offs / 4);
            last          = jx[b];
        }
        // every use of the result must be one of these CONTs, through a view of its own: the result's uses are the
        // views, each view's only use its CONT
        bool views_ok = ncont > 0 && ggml_node_get_use_count(g, ix[nn - 1]) == ncont;
        int  nviews   = 0;
        for (int b = ix[nn - 1] + 1; views_ok && b <= last; ++b) {
            const ggml_tensor * n = g->nodes[b];
            if (n->view_src == m2 && n->op != GGML_OP_CONT) {
                nviews++;
                views_ok = ggml_node_get_use_count(g, b) == 1;
            }
        }
        views_ok = views_ok && nviews == ncont;
        if (!views_ok || (m2->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            ncont = 0;
            last  = ix[nn - 1];
        }
    }
    if (rn_out) {
        compute(ctx, rn);
    }
    ink_out       o(ctx, m2, { rn_pre ? (const ggml_tensor *) rn : cur, S, q });
    // rn_pre: cur's buffer may be reused by now; the earlier norm's output is read instead, as is (rs = 1)
    const ggml_tensor * cn = rn_pre ? rn : cur;
    const float * cp   = (const float *) cn->data;
    const int64_t cs   = cn->ne[1] == 1 ? cn->nb[2] / 4 : cn->nb[1] / 4;  // token stride
    const bool    pre  = rn_pre;
    const float * Sp   = S ? (const float *) S->data : nullptr;
    const int64_t Ss1  = S ? S->nb[1] / 4 : 0, Ss2 = S ? S->nb[2] / 4 : 0;
    const float * qp   = (const float *) q->data;
    const int64_t qs1  = q->nb[1] / 4, qs2 = q->ne[2] == 1 ? 0 : q->nb[2] / 4;
    float *       op   = (float *) o.ptr;
    float *       cd0 = cdst[0], *cd1 = cdst[1], *cd2 = cdst[2], *cd3 = cdst[3];
    const int     s0 = csel[0], s1 = csel[1], s2 = csel[2], s3 = csel[3];
    const int     nco = ncont;
    const bool    to_cont = nco > 0;
    const int     nkt  = (int) nkb + 1;
    const int     nqi  = (int) nq;
    constexpr int WG   = 256;
    ctx.stream()->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(16 * 4 * (WG / 16) + 64), cgh);
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(nt * WG), sycl::range<1>(WG)),
                         [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int64_t         t    = it.get_group(0);
            const int             tid  = it.get_local_id(0);
            const sycl::sub_group sg   = it.get_sub_group();
            const int             sgi  = tid / 16;
            const int             lane = tid % 16;
            const float *         crow = cp + t * cs;
            // rms of cur
            float ss = 0.0f;
            for (int64_t d = tid; d < ne; d += WG) {
                ss += crow[d] * crow[d];
            }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float rs = pre ? 1.0f : sycl::rsqrt(ss / ne + eps);
            // scores: partial dots for (state, query)
            float acc[16][4];
#pragma unroll
            for (int a = 0; a < 16; ++a) {
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    acc[a][b] = 0.0f;
                }
            }
            for (int64_t d = tid; d < ne; d += WG) {
                float qv[4];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    qv[b] = b < nqi ? qp[b * qs1 + t * qs2 + d] : 0.0f;
                }
#pragma unroll
                for (int a = 0; a < 16; ++a) {
                    if (a < nkt) {
                        const float sv = a < nkt - 1 ? Sp[a * Ss1 + t * Ss2 + d] : crow[d] * rs;
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            acc[a][b] += sv * qv[b];
                        }
                    }
                }
            }
            // reduce: sub-group then across the 16 sub-groups through SLM
#pragma unroll
            for (int a = 0; a < 16; ++a) {
                if (a < nkt) {
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        if (b < nqi) {
                            const float v = sycl::reduce_over_group(sg, acc[a][b], sycl::plus<float>());
                            if (lane == 0) {
                                red[(a * 4 + b) * (WG / 16) + sgi] = v;
                            }
                        }
                    }
                }
            }
            sycl::group_barrier(it.get_group());
            float * sc = &red[16 * 4 * (WG / 16)];  // [16 states][4 queries] softmax weights
            if (tid < nkt * 4) {
                const int a = tid / 4, b = tid % 4;
                float     v = 0.0f;
                if (b < nqi) {
                    for (int r = 0; r < WG / 16; ++r) {
                        v += red[(a * 4 + b) * (WG / 16) + r];
                    }
                }
                sc[a * 4 + b] = v * smscale;
            }
            sycl::group_barrier(it.get_group());
            if (tid < nqi) {
                float mx = -INFINITY;
                for (int a = 0; a < nkt; ++a) {
                    mx = sycl::max(mx, sc[a * 4 + tid]);
                }
                float sum = 0.0f;
                for (int a = 0; a < nkt; ++a) {
                    const float e = sycl::exp(sc[a * 4 + tid] - mx);
                    sc[a * 4 + tid] = e;
                    sum += e;
                }
                for (int a = 0; a < nkt; ++a) {
                    sc[a * 4 + tid] /= sum;
                }
            }
            sycl::group_barrier(it.get_group());
            for (int64_t d = tid; d < ne; d += WG) {
                float ov[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                for (int a = 0; a < nkt; ++a) {
                    const float sv = a < nkt - 1 ? Sp[a * Ss1 + t * Ss2 + d] : crow[d] * rs;
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        ov[b] += sc[a * 4 + b] * sv;
                    }
                }
                if (to_cont) {
                    cd0[t * ne + d] = ov[s0];
                    if (nco > 1) {
                        cd1[t * ne + d] = ov[s1];
                    }
                    if (nco > 2) {
                        cd2[t * ne + d] = ov[s2];
                    }
                    if (nco > 3) {
                        cd3[t * ne + d] = ov[s3];
                    }
                } else {
                    for (int b = 0; b < nqi; ++b) {
                        op[(t * ne + d) * nqi + b] = ov[b];
                    }
                }
            }
        });
    });
    o.finish(ctx);
    return last;
}


// ---------------------------------------------------------------------------------------------------------------
// 7. short convolution with the residual (inkling2 graph::convolve without input-dependent taps):
//    SSM_CONV(x, w) ADD(cur, conv) SCALE -> (cur + conv(x)) * s
static int ink_fuse_conv(ggml_backend_sycl_context & ctx, ggml_cgraph * g, int i) {
    int ix[3];
    if (ink_collect(g, i, 3, ix) != 3) {
        return -1;
    }
    ggml_tensor * cv = g->nodes[ix[0]];
    ggml_tensor * ad = g->nodes[ix[1]];
    ggml_tensor * sc = g->nodes[ix[2]];
    if (cv->op != GGML_OP_SSM_CONV || ad->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE || sc->src[0] != ad ||
        !(ad->src[1] == cv || (ad->src[1] && ad->src[1]->view_src == cv)) || ink_bias_of(sc) != 0.0f) {
        return -1;
    }
    const ggml_tensor * x   = cv->src[0];
    const ggml_tensor * w   = cv->src[1];
    const ggml_tensor * cur = ad->src[0];
    const int64_t       nc  = w->ne[0];
    const int64_t       C   = w->ne[1];
    const int64_t       T   = cv->ne[1];  // tokens per sequence
    const int64_t       S   = cv->ne[2];
    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || cur->type != GGML_TYPE_F32 || nc > 8 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(cur) || !ggml_is_contiguous(sc) || x->nb[0] != 4 ||
        x->ne[0] != nc - 1 + T || x->ne[1] != C || ggml_nelements(cur) != C * T * S || ggml_nelements(sc) != C * T * S) {
        return -1;
    }
    if (!ink_uses_inside(g, ix[0], ix, 3) || !ink_uses_inside(g, ix[1], ix, 3)) {
        return -1;
    }
    ink_out       o(ctx, sc, { x, cur });
    const float * xp = (const float *) x->data;
    const float * wp = (const float *) w->data;
    const float * cp = (const float *) cur->data;
    float *       op = (float *) o.ptr;
    const int64_t xs1 = x->nb[1] / 4, xs2 = x->nb[2] / 4;
    const float   s   = ink_scale_of(sc);
    const int     ncv = (int) nc;
    if (T >= 16 && C * T * S < INT32_MAX && xs1 * C < INT32_MAX) {
        // [a770] prompt batches: x is time-major per channel and the output channel-major, so one of the two sides
        // was a stride-1027 gather per work-item (5x the bandwidth time). A work-group stages 32 channels x 64
        // tokens (+ the taps before) of x in SLM with reads along time, then writes along the channels.
        constexpr int CB = 32, TB = 64, WG = 256, XW = TB + 7;
        const int     Ci = (int) C, Ti = (int) T, xs1i = (int) xs1;
        const int64_t ncb = (C + CB - 1) / CB, ntb = (T + TB - 1) / TB;
        const int     xlen = (int) x->ne[0];
        ctx.stream()->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> sx(sycl::range<1>(CB * XW), cgh);
            cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (ncb * ntb * S) * WG), sycl::range<1>(WG)),
                             [=](sycl::nd_item<1> it) {
                const int g   = (int) it.get_group(0);
                const int cb  = g % (int) ncb;
                const int tb  = (g / (int) ncb) % (int) ntb;
                const int sq  = g / (int) (ncb * ntb);
                const int c0  = cb * CB, t0 = tb * TB;
                const int tid = (int) it.get_local_id(0);
                const int nx  = TB + ncv - 1;
                const float * xs = xp + (size_t) sq * xs2;
                for (int e = tid; e < CB * nx; e += WG) {
                    const int cl = e / nx, j = e - cl * nx;
                    const int c = c0 + cl, t = t0 + j;
                    sx[cl * XW + j] = c < Ci && t < xlen ? xs[c * xs1i + t] : 0.0f;
                }
                sycl::group_barrier(it.get_group());
                const int cl = tid % CB, c = c0 + cl;
                if (c >= Ci) {
                    return;
                }
                float wv[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    wv[k] = k < ncv ? wp[c * ncv + k] : 0.0f;
                }
                for (int tt = tid / CB; tt < TB; tt += WG / CB) {
                    const int t = t0 + tt;
                    if (t >= Ti) {
                        break;
                    }
                    float a = 0.0f;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        if (k < ncv) {
                            a += sx[cl * XW + tt + k] * wv[k];
                        }
                    }
                    const size_t o_i = (size_t) c + (size_t) Ci * ((size_t) t + (size_t) Ti * sq);
                    op[o_i] = (cp[o_i] + a) * s;
                }
            });
        });
        o.finish(ctx);
        return ix[2];
    }
    ctx.stream()->parallel_for(sycl::range<1>(C * T * S), [=](sycl::id<1> id) {
        const int64_t c  = (int) id[0] % (int) C;
        const int64_t r  = (int) id[0] / (int) C;
        const int64_t t  = (int) r % (int) T;
        const int64_t sq = (int) r / (int) T;
        const float * xr = xp + c * xs1 + sq * xs2 + t;
        float         a  = 0.0f;
        for (int k = 0; k < ncv; ++k) {
            a += xr[k] * wp[c * ncv + k];
        }
        op[id[0]] = (cp[id[0]] + a) * s;
    });
    o.finish(ctx);
    return ix[2];
}

// ---------------------------------------------------------------------------------------------------------------
// 7b. [a770] short convolution with input-dependent taps (inkling2 graph::convolve, full-attention K and V):
//    SSM_CONV(xc, w), for each lag: CONT(transpose(view of xc at lag)) MUL(., tap view of D) ADD(acc, .), then
//    ADD(cur, acc) SCALE, D = MUL_MAT(conv_proj, ...) in between. xc = CONCAT(past, transpose(cur)) [T + 3, C].
//    Run at the SSM_CONV: D first, then one kernel for the 15 other nodes (each a pass over [C, T]).
static int ink_fuse_dynconv(ggml_backend_sycl_context & ctx, ggml_cgraph * g, int i,
                            bool (*compute)(ggml_backend_sycl_context &, ggml_tensor *)) {
    ggml_tensor * cv = g->nodes[i];
    const ggml_tensor * xc = cv->src[0];
    const ggml_tensor * w  = cv->src[1];
    if (!compute || cv->op != GGML_OP_SSM_CONV || !xc || xc->op != GGML_OP_CONCAT || xc->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(xc) || xc->ne[2] != 1 || w->type != GGML_TYPE_F32 || w->ne[0] != 4 || !ggml_is_contiguous(w)) {
        return -1;
    }
    const int64_t T = xc->ne[0] - 3, C = xc->ne[1];
    if (T < 16 || cv->ne[0] != C || cv->ne[1] != T) {
        return -1;
    }
    auto base = [](const ggml_tensor * t) { while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_PERMUTE) && t->view_src) { t = t->src[0]; } return t; };
    ggml_tensor * conts[4] = {}, * muls[4] = {}, * dmm = nullptr, * fadd = nullptr, * scl = nullptr;
    const ggml_tensor * acc = cv;
    int nadds = 0, last = -1;
    for (int j = i + 1; j < g->n_nodes && j < i + 64 && !scl; ++j) {
        ggml_tensor * n = g->nodes[j];
        if (n->op == GGML_OP_RESHAPE || n->op == GGML_OP_VIEW || n->op == GGML_OP_TRANSPOSE || n->op == GGML_OP_PERMUTE ||
            n->op == GGML_OP_NONE) {
            continue;
        }
        if (n->op == GGML_OP_CONT && n->src[0]->op == GGML_OP_TRANSPOSE && n->src[0]->src[0] &&
            n->src[0]->src[0]->op == GGML_OP_VIEW && n->src[0]->src[0]->src[0] == xc) {
            const int64_t off = (int64_t) (n->src[0]->src[0]->view_offs / 4);
            const int     lag = (int) (3 - off);
            if (lag < 0 || lag > 3 || conts[lag]) {
                return -1;
            }
            conts[lag] = n;
        } else if (n->op == GGML_OP_MUL_MAT && !dmm && n->ne[0] == 32 && n->ne[1] == T) {
            dmm = n;
        } else if (n->op == GGML_OP_MUL && n->src[0] && base(n->src[0])) {
            int lag = -1;
            for (int l = 0; l < 4; ++l) {
                if (conts[l] && base(n->src[0]) == conts[l]) {
                    lag = l;
                }
            }
            if (lag < 0 || muls[lag] || !dmm || base(n->src[1]) != dmm || n->src[1]->view_offs != (size_t) lag * 4) {
                return -1;
            }
            muls[lag] = n;
        } else if (n->op == GGML_OP_ADD && nadds < 4) {
            // acc + mul
            const ggml_tensor * a0 = base(n->src[0]), * a1 = base(n->src[1]);
            bool ok = false;
            for (int l = 0; l < 4; ++l) {
                ok = ok || (muls[l] && a0 == acc && a1 == muls[l]);
            }
            if (!ok) {
                return -1;
            }
            acc = n;
            nadds++;
        } else if (n->op == GGML_OP_ADD && nadds == 4 && !fadd) {
            if (base(n->src[1]) != acc) {
                return -1;
            }
            fadd = n;
        } else if (n->op == GGML_OP_SCALE && fadd && n->src[0] == fadd) {
            scl  = n;
            last = j;
        } else {
            return -1;
        }
    }
    if (!scl || !dmm || nadds != 4 || ink_bias_of(scl) != 0.0f || !ggml_is_contiguous(scl) || scl->type != GGML_TYPE_F32 ||
        ggml_nelements(scl) != C * T || (scl->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return -1;
    }
    for (int l = 0; l < 4; ++l) {
        if (!conts[l] || !muls[l]) {
            return -1;
        }
    }
    // cur: fadd's first operand, the source of xc's transposed half
    const ggml_tensor * cur = fadd->src[0];
    if (base(cur) != base(xc->src[1]) || !ggml_is_contiguous(cur) || ggml_nelements(cur) != C * T ||
        !ggml_is_contiguous(dmm) || dmm->type != GGML_TYPE_F32 || C % 8 != 0) {
        return -1;
    }
    // every intermediate has its uses inside the pattern
    for (int j = i; j < last; ++j) {
        const ggml_tensor * n = g->nodes[j];
        if (n == dmm || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_VIEW || n->op == GGML_OP_TRANSPOSE || n->op == GGML_OP_NONE) {
            continue;
        }
        if (n->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return -1;
        }
    }
    // x is read from xc (the output often takes cur's buffer)
    if (ggml_node_get_use_count(g, i) != 1 || ink_overlap(scl, xc) || ink_overlap(scl, dmm) || ink_overlap(scl, w)) {
        return -1;
    }
    compute(ctx, dmm);
    const float * xcp = (const float *) xc->data;
    const float * wp  = (const float *) w->data;
    const float * dp  = (const float *) dmm->data;
    float *       op  = (float *) scl->data;
    const float   sv  = ink_scale_of(scl);
    const int     Ci = (int) C, Ti = (int) T;
    const int     hd = Ci / 8;  // channels a head (8 heads)
    constexpr int TT = 8;
    const int     n_tb = (Ti + TT - 1) / TT;
    ctx.stream()->parallel_for(sycl::nd_range<2>(sycl::range<2>(n_tb, (Ci + 255) / 256 * 256), sycl::range<2>(1, 256)),
                               [=](sycl::nd_item<2> it) {
        const int c  = (int) it.get_global_id(1);
        const int t0 = (int) it.get_global_id(0) * TT;
        if (c >= Ci) {
            return;
        }
        const int h = c / hd;
        // window x(c, tau) for tau = t - 3 .. t; tau < 0 from the past columns of xc
        const float * xr = xcp + (size_t) c * (Ti + 3) + 3;  // x(c, tau) = xr[tau], tau >= -3
        auto x = [&](int tau) { return xr[tau]; };
        float win[4];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            win[k + 1] = x(t0 - 3 + k);
        }
        const float w0 = wp[c * 4 + 0], w1 = wp[c * 4 + 1], w2 = wp[c * 4 + 2], w3 = wp[c * 4 + 3];
        const int t1 = sycl::min(t0 + TT, Ti);
        for (int t = t0; t < t1; ++t) {
            win[0] = win[1]; win[1] = win[2]; win[2] = win[3];
            win[3] = xr[t];
            const float * tp = dp + (size_t) t * 32 + h * 4;
            float s = win[0] * w0 + win[1] * w1 + win[2] * w2 + win[3] * w3;
            // lag l: x(t - l) * tap(l)
            s += win[3] * tp[0] + win[2] * tp[1] + win[1] * tp[2] + win[0] * tp[3];
            op[(size_t) t * Ci + c] = sv * (win[3] + s);
        }
    });
    return last;
}

// ---------------------------------------------------------------------------------------------------------------
// 8. clip (inkling2 graph::clip) + optional log-position scale:
//    [MUL(x, w)] L2_NORM(., thr) SCALE(thr) [MUL(., tau)] -> thr * xw / max(|xw|, thr) [* tau[token]]
static int ink_fuse_clip(ggml_backend_sycl_context & ctx, ggml_cgraph * g, int i) {
    int ix[4];
    const int nf = ink_collect(g, i, 4, ix);
    int       k  = 0;
    ggml_tensor * mw = nullptr;
    if (nf < 2) {
        return -1;
    }
    if (g->nodes[ix[0]]->op == GGML_OP_MUL) {
        mw = g->nodes[ix[k++]];
    }
    if (k + 2 > nf) {
        return -1;
    }
    ggml_tensor * l2 = g->nodes[ix[k]];
    ggml_tensor * sc = g->nodes[ix[k + 1]];
    if (l2->op != GGML_OP_L2_NORM || sc->op != GGML_OP_SCALE || sc->src[0] != l2 || ink_bias_of(sc) != 0.0f) {
        return -1;
    }
    if (mw && l2->src[0] != mw) {
        return -1;
    }
    int           nn  = k + 2;
    ggml_tensor * mt  = nullptr;
    if (nn < nf && g->nodes[ix[nn]]->op == GGML_OP_MUL && g->nodes[ix[nn]]->src[0] == sc) {
        mt = g->nodes[ix[nn++]];
    }
    const ggml_tensor * x   = mw ? mw->src[0] : l2->src[0];
    const ggml_tensor * w   = mw ? mw->src[1] : nullptr;
    const ggml_tensor * tau = mt ? mt->src[1] : nullptr;
    ggml_tensor *       out = mt ? mt : sc;
    const int64_t       D   = x->ne[0];
    const int64_t       rows = ggml_nrows(x);
    const int64_t       H    = x->ne[1];
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_is_contiguous(out) || D > 256 ||
        ggml_nelements(out) != ggml_nelements(x) || (w && (w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != D || (w->ne[1] != H && w->ne[1] != 1) || ggml_nelements(w) > D * H)) ||
        (tau && (tau->type != GGML_TYPE_F32 || tau->ne[0] != 1 || tau->ne[1] != 1 || tau->ne[2] != x->ne[2] ||
                 !ggml_is_contiguous(tau)))) {
        return -1;
    }
    for (int j = 0; j + 1 < nn; ++j) {
        if (!ink_uses_inside(g, ix[j], ix, nn)) {
            return -1;
        }
    }
    float eps;
    memcpy(&eps, l2->op_params, sizeof(float));
    const float   thr  = ink_scale_of(sc);
    ink_out       o(ctx, out, { x, w, tau });
    const float * xp   = (const float *) x->data;
    const float * wp   = w ? (const float *) w->data : nullptr;
    const int64_t wh   = w ? w->ne[1] : 0;
    const float * tp   = tau ? (const float *) tau->data : nullptr;
    float *       op   = (float *) o.ptr;
    const int     Di   = (int) D;
    ctx.stream()->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(rows * 16), sycl::range<1>(16)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int64_t r    = it.get_group(0);
            const int     lane = it.get_local_id(0);
            const int64_t h    = (int) r % (int) H;
            const int64_t t    = (int) r / (int) H;
            float         v[16];
            float         ss = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int d = j * 16 + lane;
                float     a = 0.0f;
                if (d < Di) {
                    a = xp[r * Di + d];
                    if (wp) {
                        a *= wp[(wh == 1 ? 0 : h) * Di + d];
                    }
                }
                v[j] = a;
                ss += a * a;
            }
            ss = sycl::reduce_over_group(it.get_sub_group(), ss, sycl::plus<float>());
            float f = thr / sycl::max(sycl::sqrt(ss), eps);
            if (tp) {
                f *= tp[t];
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int d = j * 16 + lane;
                if (d < Di) {
                    op[r * Di + d] = v[j] * f;
                }
            }
        });
    o.finish(ctx);
    return ix[nn - 1];
}

// ---------------------------------------------------------------------------------------------------------------
// 9. loop control input: CONCAT(cur[n,1,T], msg[n,1,T], dim 1) RMS_NORM -> [norm(cur); norm(msg)]
static int ink_fuse_ctrl_in(ggml_backend_sycl_context & ctx, ggml_cgraph * g, int i) {
    int ix[2];
    if (ink_collect(g, i, 2, ix) != 2) {
        return -1;
    }
    ggml_tensor * cc = g->nodes[ix[0]];
    ggml_tensor * rn = g->nodes[ix[1]];
    if (cc->op != GGML_OP_CONCAT || rn->op != GGML_OP_RMS_NORM || rn->src[0] != cc || ggml_get_op_params_i32(cc, 0) != 1) {
        return -1;
    }
    const ggml_tensor * a = cc->src[0];
    const ggml_tensor * b = cc->src[1];
    const int64_t       n = a->ne[0];
    const int64_t       T = a->ne[2];
    if (a->ne[1] != 1 || b->ne[1] != 1 || b->ne[0] != n || b->ne[2] != T || a->type != GGML_TYPE_F32 ||
        b->type != GGML_TYPE_F32 || a->nb[0] != 4 || b->nb[0] != 4 || !ggml_is_contiguous(rn) || n > 4096 ||
        !ink_uses_inside(g, ix[0], ix, 2)) {
        return -1;
    }
    float eps;
    memcpy(&eps, rn->op_params, sizeof(float));
    ink_out       o(ctx, rn, { a, b });
    const float * ap = (const float *) a->data;
    const float * bp = (const float *) b->data;
    const int64_t as = a->nb[2] / 4, bs = b->nb[2] / 4;
    float *       op = (float *) o.ptr;
    ctx.stream()->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(T * 2 * 256), sycl::range<1>(256)),
        [=](sycl::nd_item<1> it) {
            const int64_t r   = it.get_group(0);
            const int64_t t   = r / 2;
            const float * src = (r % 2 == 0) ? ap + t * as : bp + t * bs;
            float         ss  = 0.0f;
            for (int64_t d = it.get_local_id(0); d < n; d += 256) {
                ss += src[d] * src[d];
            }
            ss            = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float f = sycl::rsqrt(ss / n + eps);
            for (int64_t d = it.get_local_id(0); d < n; d += 256) {
                op[r * n + d] = src[d] * f;
            }
        });
    o.finish(ctx);
    return ix[1];
}


// ---------------------------------------------------------------------------------------------------------------
// 10. whole loop control (inkling2 graph::control) in two kernels:
//     CONCAT(cur, msg) RMS_NORM MUL_MAT(down) MUL_MAT(forget) TANH MUL(., cur) SUB(cur, .) MUL_MAT(gain) TANH MUL(., msg) ADD
//     k1: g[r] = down[r] . [rms_norm(cur); rms_norm(msg)]  (one work-group per rank row)
//     k2: out[d] = cur[d] - tanh(forget[d] . g) cur[d] + tanh(gain[d] . g) msg[d]  (one work-item per dim)
static int ink_fuse_control_all(ggml_backend_sycl_context * ctxp, const ggml_cgraph * g, int i) {
    int ix[11];
    if (ink_collect(g, i, 11, ix) != 11) {
        return -1;
    }
    ggml_tensor * n[11];
    for (int k = 0; k < 11; ++k) {
        n[k] = g->nodes[ix[k]];
    }
    const ggml_op want[11] = { GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL,
                               GGML_OP_SUB, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
    for (int k = 0; k < 11; ++k) {
        if (n[k]->op != want[k]) {
            return -1;
        }
    }
    if (!ink_is_unary(n[4], GGML_UNARY_OP_TANH) || !ink_is_unary(n[8], GGML_UNARY_OP_TANH)) {
        return -1;
    }
    ggml_tensor * cc = n[0], * rn = n[1], * md = n[2], * mf = n[3], * mg = n[7];
    const ggml_tensor * cur = cc->src[0];
    const ggml_tensor * msg = cc->src[1];
    auto is_of = [](const ggml_tensor * t, const ggml_tensor * of) { return t == of || (t && t->view_src == of); };
    if (rn->src[0] != cc || !is_of(md->src[1], rn) || mf->src[1] != md || mg->src[1] != md || n[4]->src[0] != mf ||
        n[5]->src[0] != n[4] || n[6]->src[1] != n[5] || n[8]->src[0] != mg || n[9]->src[0] != n[8] ||
        n[10]->src[0] != n[6] || n[10]->src[1] != n[9] || ggml_get_op_params_i32(cc, 0) != 1) {
        return -1;
    }
    // the cur and msg operands of the element-wise tail are cur / msg themselves (maybe reshaped)
    if (!(n[5]->src[1]->data == cur->data && n[6]->src[0]->data == cur->data && n[9]->src[1]->data == msg->data)) {
        return -1;
    }
    const ggml_tensor * Wd = md->src[0], * Wf = mf->src[0], * Wg = mg->src[0];
    const int64_t       E  = cur->ne[0];        // n_embd
    const int64_t       R  = Wd->ne[1];         // rank
    const int64_t       T  = cur->ne[2];
    if (cur->ne[1] != 1 || msg->ne[1] != 1 || msg->ne[0] != E || msg->ne[2] != T || T > 8 || R > 256 ||
        Wd->type != GGML_TYPE_F32 || Wf->type != GGML_TYPE_F32 || Wg->type != GGML_TYPE_F32 || Wd->ne[0] != 2 * E ||
        Wf->ne[0] != R || Wf->ne[1] != E || Wg->ne[0] != R || Wg->ne[1] != E || !ggml_is_contiguous(Wd) ||
        !ggml_is_contiguous(Wf) || !ggml_is_contiguous(Wg) || cur->type != GGML_TYPE_F32 || msg->type != GGML_TYPE_F32 ||
        cur->nb[0] != 4 || msg->nb[0] != 4 || !ggml_is_contiguous(n[10]) || ggml_nelements(n[10]) != E * T) {
        return -1;
    }
    for (int k = 0; k < 10; ++k) {
        if (!ink_uses_inside(g, ix[k], ix, 11)) {
            return -1;
        }
    }
    if (ctxp == nullptr) {
        return ix[10];  // match only
    }
    ggml_backend_sycl_context & ctx = *ctxp;
    float eps;
    memcpy(&eps, rn->op_params, sizeof(float));
    ggml_sycl_pool_alloc<float> gbuf(ctx.pool(), (size_t) R * T);
    float *       gp  = gbuf.get();
    const float * cp  = (const float *) cur->data;
    const float * mp  = (const float *) msg->data;
    const int64_t cs  = cur->nb[2] / 4, ms = msg->nb[2] / 4;
    const float * wd  = (const float *) Wd->data;
    const float * wf  = (const float *) Wf->data;
    const float * wg  = (const float *) Wg->data;
    float *       op  = (float *) n[10]->data;
    const int     Ri  = (int) R;
    constexpr int WG  = 256;
    // k1: one work-group per (rank row, token)
    ctx.stream()->parallel_for(
        sycl::nd_range<2>(sycl::range<2>(T, R * WG), sycl::range<2>(1, WG)), [=](sycl::nd_item<2> it) {
            const int64_t t   = it.get_group(0);
            const int64_t r   = it.get_group(1);
            const int     tid = it.get_local_id(1);
            const float * c   = cp + t * cs;
            const float * m   = mp + t * ms;
            const float * w   = wd + r * 2 * E;
            float         sc = 0.0f, sm = 0.0f, dc = 0.0f, dm = 0.0f;
            for (int64_t d = tid; d < E; d += WG) {
                const float a = c[d], b = m[d];
                sc += a * a;
                sm += b * b;
                dc += a * w[d];
                dm += b * w[E + d];
            }
            sc = sycl::reduce_over_group(it.get_group(), sc, sycl::plus<float>());
            sm = sycl::reduce_over_group(it.get_group(), sm, sycl::plus<float>());
            dc = sycl::reduce_over_group(it.get_group(), dc, sycl::plus<float>());
            dm = sycl::reduce_over_group(it.get_group(), dm, sycl::plus<float>());
            if (tid == 0) {
                gp[t * Ri + r] = dc * sycl::rsqrt(sc / E + eps) + dm * sycl::rsqrt(sm / E + eps);
            }
        });
    // k2: one sub-group of 16 per (dim, token), the rank split over the lanes
    ctx.stream()->parallel_for(
        sycl::nd_range<2>(sycl::range<2>(T, E * 16), sycl::range<2>(1, 64)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            const int64_t t    = it.get_group(0);
            const int64_t d    = it.get_global_id(1) / 16;
            const int     lane = it.get_local_id(1) % 16;
            const float * gr   = gp + t * Ri;
            const float * f    = wf + d * Ri;
            const float * gn   = wg + d * Ri;
            float         fs = 0.0f, gs = 0.0f;
            for (int k = lane; k < Ri; k += 16) {
                const float gv = gr[k];
                fs += f[k] * gv;
                gs += gn[k] * gv;
            }
            const sycl::sub_group sg = it.get_sub_group();
            fs = sycl::reduce_over_group(sg, fs, sycl::plus<float>());
            gs = sycl::reduce_over_group(sg, gs, sycl::plus<float>());
            if (lane == 0) {
                const float c = cp[t * cs + d];
                op[t * E + d] = c - sycl::tanh(fs) * c + sycl::tanh(gs) * mp[t * ms + d];
            }
        });
    return ix[10];
}

bool ggml_sycl_ink_control_match(const ggml_cgraph * g, int i, int * idx, const ggml_tensor ** t) {
    if (g->nodes[i]->op != GGML_OP_CONCAT || ink_fuse_control_all(nullptr, g, i) < 0 || ink_collect(g, i, 11, idx) != 11) {
        return false;
    }
    const ggml_tensor * cc = g->nodes[idx[0]];
    t[0] = cc->src[0];
    t[1] = cc->src[1];
    t[2] = g->nodes[idx[2]]->src[0];
    t[3] = g->nodes[idx[3]]->src[0];
    t[4] = g->nodes[idx[7]]->src[0];
    t[5] = g->nodes[idx[1]];
    t[6] = g->nodes[idx[10]];
    return t[0]->ne[2] == 1 && ggml_is_contiguous(t[0]) && ggml_is_contiguous(t[1]);
}

void ggml_sycl_ink_control_multi(sycl::queue & q, const ggml_sycl_ink_control * c, int n, int E, int R) {
    struct par {
        const float * cp[4], * mp[4], * wd[4], * wf[4], * wg[4], * nw[4];
        float *       gp[4], * op[4], * dst[4];
        float         eps[4], neps[4];
    } P{};
    GGML_ASSERT(n >= 1 && n <= 4);
    for (int k = 0; k < n; ++k) {
        P.cp[k] = c[k].cur; P.mp[k] = c[k].msg; P.wd[k] = c[k].wd; P.wf[k] = c[k].wf; P.wg[k] = c[k].wg; P.nw[k] = c[k].nw;
        P.gp[k] = c[k].g; P.op[k] = c[k].out; P.dst[k] = c[k].dst; P.eps[k] = c[k].eps; P.neps[k] = c[k].neps;
    }
    constexpr int WG = 256;
    // k1: one work-group per (control, rank row)
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(n, (size_t) R * WG), sycl::range<2>(1, WG)), [=](sycl::nd_item<2> it) {
        const int     k   = (int) it.get_group(0);
        const int     r   = (int) it.get_group(1);
        const int     tid = (int) it.get_local_id(1);
        const float * cv  = P.cp[k];
        const float * mv  = P.mp[k];
        const float * w   = P.wd[k] + (size_t) r * 2 * E;
        float         sc = 0.0f, sm = 0.0f, dc = 0.0f, dm = 0.0f;
        for (int d = tid; d < E; d += WG) {
            const float a = cv[d], b = mv[d];
            sc += a * a;
            sm += b * b;
            dc += a * w[d];
            dm += b * w[E + d];
        }
        sc = sycl::reduce_over_group(it.get_group(), sc, sycl::plus<float>());
        sm = sycl::reduce_over_group(it.get_group(), sm, sycl::plus<float>());
        dc = sycl::reduce_over_group(it.get_group(), dc, sycl::plus<float>());
        dm = sycl::reduce_over_group(it.get_group(), dm, sycl::plus<float>());
        if (tid == 0) {
            P.gp[k][r] = dc * sycl::rsqrt(sc / E + P.eps[k]) + dm * sycl::rsqrt(sm / E + P.eps[k]);
        }
    });
    // k2: one sub-group of 16 per (control, dim), the rank split over the lanes
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(n, (size_t) E * 16), sycl::range<2>(1, 64)),
                   [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                       const int     k    = (int) it.get_group(0);
                       const int     d    = (int) it.get_global_id(1) / 16;
                       const int     lane = (int) it.get_local_id(1) % 16;
                       const float * gr   = P.gp[k];
                       const float * f    = P.wf[k] + (size_t) d * R;
                       const float * gn   = P.wg[k] + (size_t) d * R;
                       float         fs = 0.0f, gs = 0.0f;
                       for (int j = lane; j < R; j += 16) {
                           const float gv = gr[j];
                           fs += f[j] * gv;
                           gs += gn[j] * gv;
                       }
                       const sycl::sub_group sg = it.get_sub_group();
                       fs = sycl::reduce_over_group(sg, fs, sycl::plus<float>());
                       gs = sycl::reduce_over_group(sg, gs, sycl::plus<float>());
                       if (lane == 0) {
                           const float cvd = P.cp[k][d];
                           P.op[k][d]      = cvd - sycl::tanh(fs) * cvd + sycl::tanh(gs) * P.mp[k][d];
                       }
                   });
    // k3: the norms
    if (c[0].nw != nullptr) {
        q.parallel_for(sycl::nd_range<2>(sycl::range<2>(n, WG), sycl::range<2>(1, WG)), [=](sycl::nd_item<2> it) {
            const int     k   = (int) it.get_group(0);
            const int     tid = (int) it.get_local_id(1);
            const float * x   = P.op[k];
            float         ss  = 0.0f;
            for (int d = tid; d < E; d += WG) {
                ss += x[d] * x[d];
            }
            ss            = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float f = sycl::rsqrt(ss / E + P.neps[k]);
            for (int d = tid; d < E; d += WG) {
                P.dst[k][d] = x[d] * f * P.nw[k][d];
            }
        });
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 4096. relative-bias table minus the sink logit: MUL_MAT(bias [16, M], R [16, H, T]) [MUL_MAT(sink proj)] SUB(., sinks
//       [1, H, T]); the sink projection the graph orders between the two runs first, unfused
static int ink_fuse_rel_table(ggml_backend_sycl_context & ctx, ggml_cgraph * g, int i,
                              bool (*compute)(ggml_backend_sycl_context &, ggml_tensor *)) {
    int ix[3];
    const int n = ink_collect(g, i, 3, ix);
    if (n < 2) {
        return -1;
    }
    const ggml_tensor * mm  = g->nodes[ix[0]];
    if (mm->op != GGML_OP_MUL_MAT || mm->src[0]->ne[0] != 16 || mm->type != GGML_TYPE_F32) {
        return -1;
    }
    int           last = 1;
    ggml_tensor * mid  = nullptr;
    if (g->nodes[ix[1]]->op != GGML_OP_SUB) {
        if (n < 3 || g->nodes[ix[2]]->op != GGML_OP_SUB) {
            return -1;
        }
        mid  = g->nodes[ix[1]];
        last = 2;
    }
    ggml_tensor *       sub = g->nodes[ix[last]];
    const ggml_tensor * sk  = sub->src[1];
    if (sub->src[0] != mm || sub->type != GGML_TYPE_F32 || !ggml_is_contiguous(sub) || !ggml_are_same_shape(mm, sub) ||
        sub->ne[2] < 16 || !ink_uses_inside(g, ix[0], ix, last + 1)) {  // prompt batches only: decode has chain kernels
        return -1;
    }
    // the middle node must not read the table, and must not be overwritten by the fused output
    if (mid && (mid->op != GGML_OP_MUL_MAT || mid->src[0] == mm || mid->src[1] == mm || ink_overlap(sub, mid) ||
                ink_overlap(sub, mid->src[0]) || ink_overlap(sub, mid->src[1]))) {
        return -1;
    }
    if (sk == mm || ink_overlap(sub, mm->src[0]) || ink_overlap(sub, mm->src[1]) || ink_overlap(sub, sk) ||
        !ggml_sycl_f32_k16_rows(*ctx.stream(), mm->src[0], mm->src[1], sk, nullptr)) {
        return -1;
    }
    // the sink projection runs before the table here, so where the allocator placed its output over an input of
    // the table (whose last use was the table) it goes to a pool buffer instead; it has no other user then
    ggml_sycl_pool_alloc<char> mid_tmp(ctx.pool());
    ggml_tensor                sk_tmp = *sk;
    if (mid && (ink_overlap(mid, mm->src[0]) || ink_overlap(mid, mm->src[1]))) {
        if (!ink_uses_inside(g, ix[1], ix, last + 1) || sk->view_src != mid) {
            GGML_ABORT("ggml-sycl: fused relative-bias table: the sink projection overlaps the table inputs");
        }
        void * orig = mid->data;
        mid->data   = mid_tmp.alloc(ggml_nbytes(mid));
        sk_tmp.data = (char *) mid->data + ((const char *) sk->data - (const char *) orig);
        const bool ok = compute(ctx, mid);
        mid->data   = orig;
        if (!ok) {
            GGML_ABORT("ggml-sycl: the sink projection before a fused relative-bias table failed");
        }
    } else if (mid && !compute(ctx, mid)) {
        GGML_ABORT("ggml-sycl: the sink projection before a fused relative-bias table failed");
    }
    if (!ggml_sycl_f32_k16_rows(*ctx.stream(), mm->src[0], mm->src[1], &sk_tmp, (float *) sub->data)) {
        GGML_ABORT("ggml-sycl: fused relative-bias table: shapes not covered");
    }
    return ix[last];
}

int ggml_sycl_ink_fuse(ggml_backend_sycl_context & ctx, ggml_cgraph * g, int i,
                       bool (*compute)(ggml_backend_sycl_context &, ggml_tensor *)) {
    const int           m    = ink_mask();
    const ggml_tensor * node = g->nodes[i];
    int                 r    = -1;
    switch (node->op) {
        case GGML_OP_SCALE:
            if (m & 1) {
                r = ink_fuse_situ(ctx, g, i);
            }
            break;
        case GGML_OP_RMS_NORM:
            if (m & (32 | 8192)) {
                r = ink_fuse_mix(ctx, g, i, !(m & 32), compute);
            }
            break;
        case GGML_OP_SSM_CONV:
            if (m & 65536) {
                r = ink_fuse_dynconv(ctx, g, i, compute);
            }
            if (r < 0 && (m & 64)) {
                r = ink_fuse_conv(ctx, g, i);
            }
            break;
        case GGML_OP_L2_NORM:
            if (m & 128) {
                r = ink_fuse_clip(ctx, g, i);
            }
            break;
        case GGML_OP_CONCAT:
            if (m & 512) {
                r = ink_fuse_control_all(&ctx, g, i);
            }
            if (r < 0 && (m & 256)) {
                r = ink_fuse_ctrl_in(ctx, g, i);
            }
            if (r < 0 && (m & 8192)) {
                r = ink_fuse_mix(ctx, g, i, true, compute);
            }
            break;
        case GGML_OP_REPEAT:
            if (m & 1024) {
                r = ink_fuse_scale_situ(ctx, g, i);
            }
            if (r < 0 && (m & 2048)) {
                r = ink_fuse_scale_sum(ctx, g, i);
            }
            if (r < 0 && (m & 2)) {
                r = ink_fuse_expert_scale(ctx, g, i);
            }
            if (r < 0 && (m & 8192) && node->ne[0] > 1) {
                r = ink_fuse_mix(ctx, g, i, true, compute);
            }
            break;
        case GGML_OP_MUL:
            if (m & 4) {
                r = ink_fuse_expert_sum(ctx, g, i);
            }
            if (r < 0 && (m & 128)) {
                r = ink_fuse_clip(ctx, g, i);
            }
            break;
        case GGML_OP_MUL_MAT_ID:
            if (m & 32768) {
                r = ink_fuse_mmid_situ(ctx, g, i, compute);
            }
            break;
        case GGML_OP_MUL_MAT:
            if (m & 4096) {
                r = ink_fuse_rel_table(ctx, g, i, compute);
            }
            break;
        case GGML_OP_UNARY:
            if ((m & 8) && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID) {
                r = ink_fuse_router(ctx, g, i);
            } else if ((m & 16) && ggml_get_unary_op(node) == GGML_UNARY_OP_TANH) {
                r = ink_fuse_control(ctx, g, i);
            }
            break;
        default:
            break;
    }
    return r;
}

// the last node of a fused chain that the decode megakernel (ink-vm.cpp) leaves to this file, or -1
int ggml_sycl_ink_fuse_span(const ggml_cgraph * g, int i) {
    if ((ink_mask() & 512) && g->nodes[i]->op == GGML_OP_CONCAT) {
        return ink_fuse_control_all(nullptr, g, i);
    }
    return -1;
}
