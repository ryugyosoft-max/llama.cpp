// [a770] Decode megakernel, see ink-vm.hpp; the device side is ink-vm-kernel.hpp.
//
// A stretch is a run of consecutive compute nodes that the VM supports (views and no-ops in between are free). Its
// nodes become 128-byte instructions; one persistent ESIMD kernel of a single work-group of VM_T hardware threads
// runs them in order. On DG2 what a small dependent kernel costs is the launch (3-5 us); inside a kernel a simple
// instruction costs ~0.3-0.5 us (a memory round trip, a few branches) and a work-group barrier ~0.2 us. So:
//  - element-wise instructions split a tensor into the same 64-aligned chunks per thread, so an instruction that reads
//    what the previous one wrote at the same elements needs no barrier and takes it from registers (forwarding);
//  - a barrier is planned only where an instruction reads or overwrites memory another thread touched since the
//    last one; reductions over one long row and long dot products carry their own barrier (partials through SLM);
//  - chains that the model repeats in every layer become one instruction: the short convolution with its window and
//    state update, the SITU activation, the weighted sum of the experts, the relative-position table.
// One work-group is one sub-slice: ~140 GB/s of cached data but only ~36 GB/s from memory, and 8 EU pairs of ALU.
// Ops over more than ~100 KB of weights (expert router logits, loop control) stay kernels of their own.
// The instructions of all stretches of a graph are uploaded once per compute through a separate queue (outside SYCL
// graph recording).
//
// GGML_SYCL_VM=1 enables it. Debugging: GGML_SYCL_VM_DEBUG=1 (plan summary, 2: rejected nodes), GGML_SYCL_VM_PROF=1
// (ticks per instruction kind; direct mode), GGML_SYCL_VM_CHECK=1 (direct mode only: every node or fused chain
// against its regular kernels), GGML_SYCL_VM_PEEP=mask (fused chains: 1 conv window, 2 SITU, 4 expert sum, 8 table).

#include "ink-vm.hpp"
#include "ink-fuse.hpp"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ink-vm-kernel.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace ink_vm;

namespace {

// ---- host side ----------------------------------------------------------------------------------------------

struct vm_range {
    const char * lo = nullptr, * hi = nullptr;
    int          chunk = 0;  // != 0: element-aligned access (thread of element e = e / chunk)
};

struct vm_meta {  // per instruction, host only
    std::vector<vm_range> wr;
    std::vector<vm_range> rd;
    bool                  inner  = false;  // carries a barrier between its reads and its writes
    bool                  leaves = false;  // leaves its result in the forwarding registers
};

struct vm_unit {  // the instructions of one node or of a fused chain, for GGML_SYCL_VM_CHECK
    int              ins0, n_ins;
    std::vector<int> ref;       // the nodes whose regular kernels compute the same
    int              out;       // node whose output is compared
    int              out2 = -1; // a second one (the state a fused convolution stores)
};

struct vm_stretch {
    int first, last;  // node indices
    int ins0, n_ins;  // instruction range (final list, barriers included)
    int unit0, n_units;
};

struct vm_state {
    std::vector<vm_stretch>  stretches;
    std::vector<int>         node_stretch;  // per node: stretch index or -1
    std::vector<vm_ins>      host;
    std::vector<vm_unit>     units;
    static constexpr int     NBUF = 8;
    vm_ins *                 buf[NBUF]  = {};
    size_t                   cap[NBUF]  = {};
    int                      cur        = 0;
    sycl::queue *            upq        = nullptr;
    const ggml_cgraph *      planned    = nullptr;
    uint64_t *               prof       = nullptr;  // [n_ins + n_stretches]
    size_t                   prof_cap   = 0;
    std::vector<std::string> prof_lab;
    std::map<std::string, std::pair<double, long>> prof_acc;
    long                     prof_graphs = 0;
    bool                     active     = false;
    std::map<const void *, float *> conv_taps;  // rearranged short-convolution weights, by weight data pointer
};

vm_state g_vm;

bool vm_enabled() {
    static const bool on = getenv("GGML_SYCL_VM") ? atoi(getenv("GGML_SYCL_VM")) != 0 : false;
    return on;
}
bool vm_check() {
    static const bool on = getenv("GGML_SYCL_VM_CHECK") && atoi(getenv("GGML_SYCL_VM_CHECK"));
    return on;
}
int vm_debug() {
    static const int v = getenv("GGML_SYCL_VM_DEBUG") ? atoi(getenv("GGML_SYCL_VM_DEBUG")) : 0;
    return v;
}
int vm_peep() {
    static const int v = getenv("GGML_SYCL_VM_PEEP") ? (int) strtol(getenv("GGML_SYCL_VM_PEEP"), nullptr, 0) : 0xff;
    return v;
}

bool is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_VIEW ||
           t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

bool decode_graph(const ggml_cgraph * g) {
    bool mmid = false;
    for (int i = 0; i < g->n_nodes; ++i) {
        const ggml_tensor * n = g->nodes[i];
        if (n->op == GGML_OP_MUL_MAT_ID) {
            mmid = true;
            if (n->src[2]->ne[1] > 8) {
                return false;
            }
        }
    }
    return mmid;
}

// 31-bit extents and 4-byte aligned strides
bool small_f32(const ggml_tensor * t, ggml_type ty = GGML_TYPE_F32) {
    if (t->type != ty || ggml_nelements(t) >= (1 << 30) || ggml_nelements(t) < 1) {
        return false;
    }
    int64_t ext = 0;
    for (int d = 0; d < 4; ++d) {
        if (t->nb[d] % 4 != 0 || t->nb[d] >= INT32_MAX) {
            return false;
        }
        ext += (t->ne[d] - 1) * (int64_t) t->nb[d];
    }
    return ext < INT32_MAX;
}

bool cont_f32(const ggml_tensor * t) {
    return small_f32(t) && ggml_is_contiguous(t);
}

bool same_shape(const ggml_tensor * a, const ggml_tensor * b) {
    return a->ne[0] == b->ne[0] && a->ne[1] == b->ne[1] && a->ne[2] == b->ne[2] && a->ne[3] == b->ne[3];
}

int vm_chunk(int64_t n) {
    const int64_t c = (n + VM_T - 1) / VM_T;
    return (int) std::max<int64_t>(64, (c + 63) / 64 * 64);
}

vm_range rng(const void * p, int64_t bytes, int chunk = 0) {
    return { (const char *) p, (const char *) p + bytes, chunk };
}
vm_range rng(const ggml_tensor * t, int chunk = 0) {
    return { (const char *) t->data, (const char *) t->data + ggml_nbytes(t), chunk };
}
bool overlap(const vm_range & a, const vm_range & b) {
    return a.lo < b.hi && b.lo < a.hi;
}
void set_ptr(vm_ins & I, int ip_lo, const void * p) {
    const uint64_t v = (uint64_t) (uintptr_t) p;
    I.ip[ip_lo]      = (int32_t) (uint32_t) v;
    I.ip[ip_lo + 1]  = (int32_t) (uint32_t) (v >> 32);
}

// the element order of t as e = i0 + m0*i1 with byte offset i0*s0 + i1*s1
bool fold2(const ggml_tensor * t, int & m0, int & s0, int & s1) {
    int64_t ne[4], nb[4];
    int     k = 0;
    for (int d = 0; d < 4; ++d) {
        if (t->ne[d] > 1) {
            ne[k] = t->ne[d];
            nb[k] = (int64_t) t->nb[d];
            k++;
        }
    }
    if (k == 0) {
        m0 = 1; s0 = 0; s1 = 0;
        return true;
    }
    if (k == 1) {
        m0 = 1; s0 = 0; s1 = (int) nb[0];
        return true;
    }
    for (int d = 2; d < k; ++d) {
        if (nb[d] != ne[d - 1] * nb[d - 1]) {
            return false;
        }
    }
    m0 = (int) ne[0]; s0 = (int) nb[0]; s1 = (int) nb[1];
    return true;
}

// the offsets of dst under the element order of src (same squeeze): dst sub-view strides of the dims src spans
bool fold2_as(const ggml_tensor * src, const ggml_tensor * dst, int & s0, int & s1) {
    int64_t ne[4], nb[4];
    int     k = 0;
    for (int d = 0; d < 4; ++d) {
        if (src->ne[d] > 1) {
            ne[k] = src->ne[d];
            nb[k] = (int64_t) dst->nb[d];
            k++;
        }
    }
    if (k == 0) {
        s0 = 0; s1 = 0;
        return true;
    }
    if (k == 1) {
        s0 = 0; s1 = (int) nb[0];
        return true;
    }
    for (int d = 2; d < k; ++d) {
        if (nb[d] != ne[d - 1] * nb[d - 1]) {
            return false;
        }
    }
    s0 = (int) nb[0]; s1 = (int) nb[1];
    return true;
}

// every consumer of t (directly or through a view) is one of the nodes in `in`
bool users_inside(const ggml_cgraph * g, const ggml_tensor * t, const std::set<const ggml_tensor *> & in) {
    if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return false;
    }
    for (int k = 0; k < g->n_nodes; ++k) {
        const ggml_tensor * n = g->nodes[k];
        if (is_view_or_noop(n) || in.count(n)) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC && n->src[s]; ++s) {
            if (n->src[s] == t || n->src[s]->view_src == t) {
                return false;
            }
        }
    }
    return true;
}

bool is_of(const ggml_tensor * t, const ggml_tensor * of) {
    return t == of || (t && t->view_src == of);
}

struct vm_enc {
    std::vector<vm_ins>  ins;
    std::vector<vm_meta> meta;
    const char *         why = "";

    vm_ins & add(int op, int sub, int64_t n, int chunk) {
        vm_ins I{};
        I.op    = op;
        I.sub   = sub;
        I.n     = (int32_t) n;
        I.chunk = chunk;
        ins.push_back(I);
        meta.emplace_back();
        return ins.back();
    }
    vm_meta & m() { return meta.back(); }

    // dst[e] = a[e]*k1 + b[e]*k2 + k3 or a[e]*b[e], contiguous, one step when it fits
    void ew_fast(void * dst, const void * a, const void * b, int64_t n, bool mul, float k1, float k2, float k3) {
        const int ch = vm_chunk(n);
        vm_ins &  I  = add(VM_EW, mul, n, ch);
        I.flags      = FL_FAST | (b ? FL_HAS_B : 0);
        I.p[0]       = (uint64_t) (uintptr_t) dst;
        I.p[1]       = (uint64_t) (uintptr_t) a;
        I.p[2]       = (uint64_t) (uintptr_t) b;
        I.fp[0]      = k1;
        I.fp[1]      = k2;
        I.fp[2]      = k3;
        m().wr       = { rng(dst, 4 * n, ch) };
        m().rd       = { rng(a, 4 * n, ch) };
        if (b) {
            m().rd.push_back(rng(b, 4 * n, ch));
        }
        m().leaves = true;
    }
    static bool fast_ok(int64_t n) { return n % 64 == 0 && vm_chunk(n) <= VM_W; }

    // dst[0..n) = src[0..n), both contiguous f32
    void copy(void * dst, const void * src, int64_t n) {
        if (fast_ok(n)) {
            ew_fast(dst, src, nullptr, n, false, 1.0f, 0.0f, 0.0f);
            return;
        }
        const int ch = vm_chunk(n);
        vm_ins &  I  = add(VM_EWX, EW_COPY, n, ch);
        I.p[0]       = (uint64_t) (uintptr_t) dst;
        I.p[1]       = (uint64_t) (uintptr_t) src;
        m().wr       = { rng(dst, 4 * n, ch) };
        m().rd       = { rng(src, 4 * n, ch) };
    }
    void fill(void * dst, int64_t n, float v) {
        const int ch = vm_chunk(n);
        vm_ins &  I  = add(VM_EWX, EW_FILL, n, ch);
        I.p[0]       = (uint64_t) (uintptr_t) dst;
        I.fp[0]      = v;
        m().wr       = { rng(dst, 4 * n, ch) };
    }
    // generic strided copy of n elements; rd / wr: the whole tensors
    void copy2d(void * dst, const void * src, int64_t n, int m0, int sb0, int sb1, int db0, int db1, bool from_i32,
                const vm_range & rd, const vm_range & wr) {
        vm_ins & I = add(VM_COPY2D, 0, n, vm_chunk(n));
        I.p[0]     = (uint64_t) (uintptr_t) dst;
        I.p[1]     = (uint64_t) (uintptr_t) src;
        I.ip[0]    = m0;
        I.ip[1]    = sb0;
        I.ip[2]    = sb1;
        I.ip[3]    = db0;
        I.ip[4]    = db1;
        I.ip[5]    = from_i32;
        I.fp[0]    = 1.0f / (float) m0;
        m().wr     = { wr };
        m().rd     = { rd };
    }

    bool fail(const char * w) {
        why = w;
        return false;
    }

    // unary / binary element-wise node with a contiguous f32 output
    bool ew(const ggml_tensor * n, int sub, const ggml_tensor * a, const ggml_tensor * b, float f0, float f1) {
        if (!cont_f32(n)) {
            return fail("dst");
        }
        const int64_t ne = ggml_nelements(n);
        const int     ch = vm_chunk(ne);
        if (a && (!small_f32(a) || !same_shape(n, a) || a->nb[0] != 4)) {
            return fail("src0");
        }
        if (b && !small_f32(b)) {
            return fail("src1");
        }
        // the branch-free form
        if (fast_ok(ne) && a && ggml_is_contiguous(a) && (!b || (same_shape(n, b) && ggml_is_contiguous(b))) &&
            (sub == EW_ADD || sub == EW_SUB || sub == EW_MUL || sub == EW_SCALE)) {
            if (sub == EW_SCALE) {
                ew_fast(n->data, a->data, nullptr, ne, false, f0, 0.0f, f1);
            } else {
                ew_fast(n->data, a->data, b->data, ne, sub == EW_MUL, 1.0f, sub == EW_SUB ? -1.0f : 1.0f, 0.0f);
            }
            return true;
        }
        vm_ins  I{};
        vm_meta M;
        I.op    = VM_EWX;
        I.sub   = sub;
        I.n     = (int32_t) ne;
        I.chunk = ch;
        I.fp[0] = f0;
        I.fp[1] = f1;
        I.p[0]  = (uint64_t) (uintptr_t) n->data;
        M.wr    = { rng(n, ch) };
        if (a) {
            I.p[1] = (uint64_t) (uintptr_t) a->data;
            if (ggml_is_contiguous(a)) {
                M.rd.push_back(rng(a, ch));
            } else {
                // rows of ne0 at nb1, regular above
                if (a->ne[0] % 64 != 0 || (a->ne[2] > 1 && a->nb[2] != a->ne[1] * a->nb[1]) ||
                    (a->ne[3] > 1 && a->nb[3] != a->ne[2] * a->nb[2])) {
                    return fail("src0 strides");
                }
                I.ip[0] = 1;
                I.ip[1] = (int32_t) a->ne[0];
                I.ip[2] = (int32_t) a->nb[1];
                I.fp[3] = 1.0f / (float) a->ne[0];
                M.rd.push_back(rng(a));
            }
        }
        if (b) {
            I.p[2] = (uint64_t) (uintptr_t) b->data;
            if (same_shape(n, b) && ggml_is_contiguous(b)) {
                I.ip[3] = 1;
                M.rd.push_back(rng(b, ch));
            } else if (ggml_nelements(b) == 1) {
                I.ip[3] = 2;
                M.rd.push_back(rng(b));
            } else if (b->ne[0] == 1 && b->ne[1] == n->ne[1] && b->ne[2] == 1 && b->ne[3] == 1 && n->ne[2] == 1 && n->ne[3] == 1) {
                I.ip[3] = 3;
                I.ip[4] = (int32_t) n->ne[0];
                I.ip[5] = (int32_t) b->nb[1];
                I.fp[2] = 1.0f / (float) n->ne[0];
                M.rd.push_back(rng(b));
            } else {
                return fail("src1 broadcast");
            }
        }
        M.leaves = ne % 64 == 0 && ch <= VM_W;
        ins.push_back(I);
        meta.push_back(M);
        return true;
    }

    // whether node idx runs in the VM; appends its instructions. next_node: the compute node after it (or null)
    bool encode(const ggml_cgraph * g, int idx, const ggml_tensor * next_node, bool & elide) {
        const ggml_tensor * n  = g->nodes[idx];
        const ggml_tensor * s0 = n->src[0];
        const ggml_tensor * s1 = n->src[1];
        elide = false;
        switch (n->op) {
            case GGML_OP_ADD: return ew(n, EW_ADD, s0, s1, 0, 0);
            case GGML_OP_SUB: return ew(n, EW_SUB, s0, s1, 0, 0);
            case GGML_OP_MUL: return ew(n, EW_MUL, s0, s1, 0, 0);
            case GGML_OP_DIV: return ew(n, EW_DIV, s0, s1, 0, 0);
            case GGML_OP_UNARY: {
                const ggml_unary_op u = ggml_get_unary_op(n);
                if (u == GGML_UNARY_OP_TANH) {
                    return ew(n, EW_TANH, s0, nullptr, 0, 0);
                }
                if (u == GGML_UNARY_OP_SIGMOID) {
                    return ew(n, EW_SIGMOID, s0, nullptr, 0, 0);
                }
                return fail("unary");
            }
            case GGML_OP_LOG: return ew(n, EW_LOG, s0, nullptr, 0, 0);
            case GGML_OP_CLAMP:
            case GGML_OP_SCALE: {
                float f0, f1;
                memcpy(&f0, (const float *) n->op_params + 0, sizeof(float));
                memcpy(&f1, (const float *) n->op_params + 1, sizeof(float));
                return ew(n, n->op == GGML_OP_CLAMP ? EW_CLAMP : EW_SCALE, s0, nullptr, f0, f1);
            }
            case GGML_OP_FILL: {
                if (!cont_f32(n)) {
                    return fail("dst");
                }
                float f0;
                memcpy(&f0, n->op_params, sizeof(float));
                fill(n->data, ggml_nelements(n), f0);
                return true;
            }
            case GGML_OP_REPEAT:
                if (!cont_f32(n) || !cont_f32(s0) || !same_shape(n, s0)) {
                    return fail("repeat");
                }
                copy(n->data, s0->data, ggml_nelements(n));
                return true;
            case GGML_OP_CONT:
            case GGML_OP_CPY:
            case GGML_OP_DUP: {
                if (!cont_f32(n) || ggml_nelements(s0) != ggml_nelements(n)) {
                    return fail("dst");
                }
                const bool i32 = s0->type == GGML_TYPE_I32;
                if (!small_f32(s0, i32 ? GGML_TYPE_I32 : GGML_TYPE_F32)) {
                    return fail("src");
                }
                // a transposed copy whose only reader is the weighted sum of the next node (depth mix)
                if (n->op == GGML_OP_CONT && next_node && wsum_of(g, idx, next_node)) {
                    elide = true;
                    return true;
                }
                int m0, sb0, sb1;
                if (!fold2(s0, m0, sb0, sb1)) {
                    return fail("src strides");
                }
                const int64_t ne = ggml_nelements(n);
                if (!i32 && ((m0 == 1 && (sb1 == 4 || ne == 1)) || (sb0 == 4 && sb1 == 4 * m0))) {
                    copy(n->data, s0->data, ne);
                } else {
                    copy2d(n->data, s0->data, ne, m0, sb0, sb1, 4, 4 * m0, i32, rng(s0), rng(n));
                }
                return true;
            }
            case GGML_OP_CONCAT: {
                if (!cont_f32(n) || !small_f32(s0) || !small_f32(s1)) {
                    return fail("concat");
                }
                const int dim = ggml_get_op_params_i32(n, 0);
                for (int s = 0; s < 2; ++s) {
                    const ggml_tensor * src = s ? s1 : s0;
                    char *              dp  = (char *) n->data + (s ? s0->ne[dim] * n->nb[dim] : 0);
                    int                 m0, sb0, sb1, db0, db1;
                    if (!fold2(src, m0, sb0, sb1) || !fold2_as(src, n, db0, db1)) {
                        ins.clear();
                        meta.clear();
                        return fail("concat strides");
                    }
                    const int64_t ne   = ggml_nelements(src);
                    const bool    scon = (m0 == 1 && (sb1 == 4 || ne == 1)) || (sb0 == 4 && sb1 == 4 * m0);
                    const bool    dcon = (m0 == 1 && (db1 == 4 || ne == 1)) || (db0 == 4 && db1 == 4 * m0);
                    if (scon && dcon) {
                        copy(dp, src->data, ne);
                    } else {
                        // the destination span of this source
                        const int64_t span = (int64_t) (m0 - 1) * db0 + (ne / m0 - 1) * db1 + 4;
                        copy2d(dp, src->data, ne, m0, sb0, sb1, db0, db1, false, rng(src), rng(dp, span));
                    }
                }
                return true;
            }
            case GGML_OP_PAD: {
                // zeros after the end of the last dimension only
                if (!pad_tail(n)) {
                    return fail("pad");
                }
                const int64_t ns = ggml_nelements(s0), nd = ggml_nelements(n);
                copy(n->data, s0->data, ns);
                if (nd > ns) {
                    fill((float *) n->data + ns, nd - ns, 0.0f);
                }
                return true;
            }
            case GGML_OP_GET_ROWS: {
                if (!cont_f32(n) || !small_f32(s0) || s1->type != GGML_TYPE_I32 || !ggml_is_contiguous(s1) || s0->nb[0] != 4 ||
                    s0->ne[2] != 1 || s0->ne[3] != 1) {
                    return fail("get_rows");
                }
                const int64_t nr = ggml_nelements(s1);
                if (nr == 1) {
                    // one row: a copy from a row picked at run time
                    const int64_t ne = n->ne[0];
                    if ((uint64_t) s0->ne[1] * s0->nb[1] >= UINT32_MAX) {
                        return fail("get_rows size");
                    }
                    const int ch = vm_chunk(ne);
                    vm_ins &  I  = add(VM_EWX, EW_COPY, ne, ch);
                    I.p[0]       = (uint64_t) (uintptr_t) n->data;
                    I.p[1]       = (uint64_t) (uintptr_t) s0->data;
                    I.p[3]       = (uint64_t) (uintptr_t) s1->data;
                    I.ip[0]      = 2;
                    I.ip[2]      = (int32_t) s0->nb[1];
                    m().wr       = { rng(n, ch) };
                    m().rd       = { rng(s0), rng(s1) };
                    m().leaves   = ne % 64 == 0 && ch <= VM_W;
                    return true;
                }
                if (n->ne[0] == 1) {
                    vm_ins & I = add(VM_GETROWS, 0, nr, vm_chunk(nr));
                    I.p[0]     = (uint64_t) (uintptr_t) n->data;
                    I.p[1]     = (uint64_t) (uintptr_t) s0->data;
                    I.p[2]     = (uint64_t) (uintptr_t) s1->data;
                    I.ip[0]    = (int32_t) s0->nb[1];
                    m().wr     = { rng(n) };
                    m().rd     = { rng(s0), rng(s1) };
                    return true;
                }
                return fail("get_rows shape");
            }
            case GGML_OP_SSM_CONV: {
                if (!cont_f32(n) || !cont_f32(s0) || !cont_f32(s1) || s0->ne[0] != 4 || s1->ne[0] != 4 || s0->ne[1] != s1->ne[1] ||
                    s0->ne[2] != 1 || n->ne[0] != s1->ne[1] || ggml_nelements(n) != n->ne[0] || n->ne[0] % 64 != 0) {
                    return fail("ssm_conv");
                }
                const int64_t C  = n->ne[0];
                const int     ch = vm_chunk(C);
                vm_ins &      I  = add(VM_CONV, 0, C, ch);
                I.p[0]           = (uint64_t) (uintptr_t) n->data;
                I.p[1]           = (uint64_t) (uintptr_t) s0->data;
                I.p[2]           = (uint64_t) (uintptr_t) s1->data;
                m().wr           = { rng(n, ch) };
                m().rd           = { rng(s0), rng(s1) };
                m().leaves       = ch <= VM_W;
                return true;
            }
            case GGML_OP_SET_ROWS: {
                if (!cont_f32(s0) || s1->type != GGML_TYPE_I64 || ggml_nelements(s1) != 1 || ggml_nelements(s0) != s0->ne[0] ||
                    (n->type != GGML_TYPE_Q8_0 && n->type != GGML_TYPE_F16) || s0->ne[0] % 64 != 0 || n->ne[0] != s0->ne[0] ||
                    n->ne[2] != 1 || n->ne[3] != 1 || (uint64_t) n->ne[1] * n->nb[1] >= UINT32_MAX) {
                    return fail("set_rows");
                }
                const int64_t ne = s0->ne[0];
                const int     ch = vm_chunk(ne);
                vm_ins &      I  = add(VM_SETROWS, n->type == GGML_TYPE_Q8_0 ? 0 : 1, ne, ch);
                I.p[0]           = (uint64_t) (uintptr_t) n->data;
                I.p[1]           = (uint64_t) (uintptr_t) s0->data;
                I.p[2]           = (uint64_t) (uintptr_t) s1->data;
                I.ip[0]          = (int32_t) n->nb[1];
                m().wr           = { rng(n) };
                m().rd           = { rng(s0, ch), rng(s1) };
                return true;
            }
            case GGML_OP_RMS_NORM:
            case GGML_OP_L2_NORM:
            case GGML_OP_SUM_ROWS:
            case GGML_OP_SOFT_MAX: {
                if (!cont_f32(n) || !cont_f32(s0)) {
                    return fail("norm");
                }
                float f0;
                memcpy(&f0, n->op_params, sizeof(float));
                if (n->op == GGML_OP_SOFT_MAX) {
                    float mb;
                    memcpy(&mb, (const float *) n->op_params + 1, sizeof(float));
                    if (n->src[1] || n->src[2] || mb != 0.0f || !(f0 > 0.0f) || s0->ne[0] > 64) {
                        return fail("soft_max");
                    }
                }
                const int64_t ne0  = s0->ne[0];
                const int64_t rows = ggml_nelements(s0) / ne0;
                const int     sub  = n->op == GGML_OP_RMS_NORM ? 0 : n->op == GGML_OP_L2_NORM ? 1 : n->op == GGML_OP_SUM_ROWS ? 2 : 3;
                if (sub <= 1 && rows == 1 && ne0 >= 256 && fast_ok(ne0)) {
                    const int ch = vm_chunk(ne0);
                    vm_ins &  I  = add(VM_NORM1, sub, ne0, ch);
                    I.p[0]       = (uint64_t) (uintptr_t) n->data;
                    I.p[1]       = (uint64_t) (uintptr_t) s0->data;
                    I.fp[0]      = f0;
                    m().wr       = { rng(n, ch) };
                    m().rd       = { rng(s0, ch) };
                    m().inner    = true;
                    m().leaves   = true;
                    return true;
                }
                if (ne0 > 256 || (ne0 > 64 && ne0 % 64 != 0)) {
                    return fail("row length");
                }
                vm_ins & I = add(VM_ROWS, sub, rows, (int) ((rows + VM_T - 1) / VM_T));
                I.p[0]     = (uint64_t) (uintptr_t) n->data;
                I.p[1]     = (uint64_t) (uintptr_t) s0->data;
                I.ip[0]    = (int32_t) ne0;
                I.ip[1]    = (int32_t) (4 * ne0);
                I.ip[2]    = (int32_t) (4 * n->ne[0]);
                I.fp[0]    = f0;
                m().wr     = { rng(n) };
                m().rd     = { rng(s0) };
                return true;
            }
            case GGML_OP_ARGSORT: {
                if (n->type != GGML_TYPE_I32 || !ggml_is_contiguous(n) || !cont_f32(s0) || ggml_nelements(s0) != s0->ne[0] ||
                    s0->ne[0] != 128 || VM_T < 8) {
                    return fail("argsort");
                }
                vm_ins & I = add(VM_ARGSORT, ggml_get_op_params_i32(n, 0) != 0, s0->ne[0], 16);
                I.p[0]     = (uint64_t) (uintptr_t) n->data;
                I.p[1]     = (uint64_t) (uintptr_t) s0->data;
                m().wr     = { rng(n) };
                m().rd     = { rng(s0) };
                return true;
            }
            case GGML_OP_MUL_MAT: return mul_mat(g, idx);
            default:
                return fail("op");
        }
    }

    // PAD that only appends zeros after the end of the last dimension, contiguous f32
    static bool pad_tail(const ggml_tensor * n) {
        const ggml_tensor * s0 = n->src[0];
        if (!cont_f32(n) || !cont_f32(s0) || ggml_get_op_params_i32(n, 8) != 0) {
            return false;
        }
        int last = 0;
        for (int d = 0; d < 4; ++d) {
            if (n->ne[d] > 1) {
                last = d;
            }
        }
        for (int d = 0; d < 4; ++d) {
            const int lp0 = ggml_get_op_params_i32(n, 2 * d), rp0 = ggml_get_op_params_i32(n, 2 * d + 1);
            if (lp0 != 0 || (rp0 != 0 && d != last) || (d != last && n->ne[d] != s0->ne[d])) {
                return false;
            }
        }
        return true;
    }

    // the transposed states of a depth mix: CONT(TRANSPOSE(X)) read only by MUL_MAT(scores[K, 1], .) -> [1, n]
    static const ggml_tensor * wsum_states(const ggml_tensor * mm) {
        const ggml_tensor * A = mm->src[0];
        const ggml_tensor * B = mm->src[1];
        if (mm->op != GGML_OP_MUL_MAT || !B || B->op != GGML_OP_CONT || !B->src[0] || B->src[0]->op != GGML_OP_TRANSPOSE) {
            return nullptr;
        }
        const ggml_tensor * X = B->src[0]->src[0];
        const int64_t       K = A->ne[0];
        if (!X || !small_f32(X) || !cont_f32(A) || !cont_f32(mm) || K < 1 || K > 8 || A->ne[1] != 1 || ggml_nelements(A) != K ||
            X->nb[0] != 4 || X->ne[1] != K || X->ne[2] != 1 || X->ne[3] != 1 || !fast_ok(X->ne[0]) || mm->ne[0] != 1 ||
            ggml_nelements(mm) != X->ne[0] || B->ne[0] != K || B->ne[1] != X->ne[0]) {
            return nullptr;
        }
        return X;
    }
    static bool wsum_of(const ggml_cgraph * g, int cont_idx, const ggml_tensor * next_node) {
        return next_node->src[1] == g->nodes[cont_idx] && wsum_states(next_node) != nullptr &&
               ggml_node_get_use_count(g, cont_idx) == 1 && !(g->nodes[cont_idx]->flags & GGML_TENSOR_FLAG_OUTPUT);
    }

    // dst[e] = sum_k w[k] (w2[k]) a[e + k*ast]
    void wsum(void * dst, const void * a, int64_t n, int nk, int ast, const ggml_tensor * w, int wst, const ggml_tensor * w2, int w2st) {
        const int ch = vm_chunk(n);
        vm_ins &  I  = add(VM_WSUM, 0, n, ch);
        I.p[0]       = (uint64_t) (uintptr_t) dst;
        I.p[1]       = (uint64_t) (uintptr_t) a;
        I.p[2]       = (uint64_t) (uintptr_t) w->data;
        I.p[3]       = (uint64_t) (uintptr_t) (w2 ? w2->data : nullptr);
        I.ip[0]      = nk;
        I.ip[1]      = ast;
        I.ip[2]      = wst;
        I.ip[3]      = w2 ? w2st : 0;
        m().wr       = { rng(dst, 4 * n, ch) };
        m().rd.push_back(rng(w));
        if (w2) {
            m().rd.push_back(rng(w2));
        }
        for (int k = 0; k < nk; ++k) {
            m().rd.push_back(rng((const char *) a + (int64_t) k * ast, 4 * n, ch));
        }
        m().leaves = true;
    }

    // K = 16 table: dst[r + drows*c] = sum_k A[k, r] B[k, c] - bias[c]
    void mm16(void * dst, const ggml_tensor * A, int64_t rows_a, int64_t drows, const ggml_tensor * B, const ggml_tensor * bias) {
        const int64_t c16 = ((drows + VM_T - 1) / VM_T + 15) / 16 * 16;
        vm_ins &      I   = add(VM_MM16, 0, drows, (int) c16);
        I.p[0]            = (uint64_t) (uintptr_t) dst;
        I.p[1]            = (uint64_t) (uintptr_t) A->data;
        I.p[2]            = (uint64_t) (uintptr_t) B->data;
        I.p[3]            = (uint64_t) (uintptr_t) (bias ? bias->data : nullptr);
        I.ip[0]           = (int32_t) rows_a;
        I.ip[1]           = (int32_t) B->ne[1];
        I.ip[2]           = (int32_t) A->nb[1];
        I.ip[4]           = (int32_t) drows;
        I.ip[5]           = bias ? (int32_t) bias->nb[1] : 0;
        m().wr            = { rng(dst, 4 * drows * B->ne[1]) };
        m().rd            = { rng(A), rng(B) };
        if (bias) {
            m().rd.push_back(rng(bias));
        }
    }
    static bool mm16_ok(const ggml_tensor * A, const ggml_tensor * B) {
        return A->type == GGML_TYPE_F32 && A->ne[0] == 16 && A->nb[0] == 4 && A->ne[2] == 1 && A->ne[3] == 1 && small_f32(A) &&
               cont_f32(B) && B->ne[0] == 16 && B->ne[1] <= 24 && B->ne[2] == 1 && B->ne[3] == 1;
    }

    bool mul_mat(const ggml_cgraph * g, int idx) {
        const ggml_tensor * n = g->nodes[idx];
        const ggml_tensor * A = n->src[0];
        const ggml_tensor * B = n->src[1];
        if (!cont_f32(n) || A->ne[2] != 1 || A->ne[3] != 1 || B->ne[2] != 1 || B->ne[3] != 1 || !small_f32(B) || B->nb[0] != 4) {
            return fail("mul_mat shape");
        }
        const int64_t K = A->ne[0], rows = A->ne[1], cols = B->ne[1];
        if (const ggml_tensor * X = wsum_states(n)) {
            wsum(n->data, X->data, X->ne[0], (int) K, (int) X->nb[1], A, 4, nullptr, 0);
            return true;
        }
        const bool   bf  = A->type == GGML_TYPE_BF16;
        const size_t esz = bf ? 2 : 4;
        if ((A->type != GGML_TYPE_F32 && !bf) || A->nb[0] != esz || (int64_t) A->nb[1] >= INT32_MAX || ggml_nbytes(A) > (192 << 10)) {
            return fail("mul_mat src0");
        }
        if (K >= 256 && fast_ok(K) && rows * cols <= VM_T && ((!bf && rows <= 8 && cols <= 4) || (bf && cols == 1 && rows <= 32))) {
            const int ch = vm_chunk(K);
            vm_ins &  I  = add(VM_DOTS, bf, K, ch);
            I.p[0]       = (uint64_t) (uintptr_t) n->data;
            I.p[1]       = (uint64_t) (uintptr_t) A->data;
            I.p[2]       = (uint64_t) (uintptr_t) B->data;
            I.ip[0]      = (int32_t) rows;
            I.ip[1]      = (int32_t) cols;
            I.ip[2]      = (int32_t) A->nb[1];
            I.ip[3]      = (int32_t) B->nb[1];
            I.ip[5]      = (int32_t) ((K + ch - 1) / ch);
            I.fp[0]      = 1.0f / (float) rows;
            m().wr       = { rng(n) };
            for (int r = 0; r < rows; ++r) {
                m().rd.push_back(rng((const char *) A->data + r * A->nb[1], esz * K, bf ? 0 : ch));
            }
            for (int c = 0; c < cols; ++c) {
                m().rd.push_back(rng((const char *) B->data + c * B->nb[1], 4 * K, ch));
            }
            m().inner = true;
            return true;
        }
        if (bf) {
            return fail("mul_mat bf16");
        }
        if (mm16_ok(A, B)) {
            mm16(n->data, A, rows, rows, B, nullptr);
            return true;
        }
        if ((K == 128 && rows <= 4 * VM_T && cols % 4 == 0) || (K == 64 && rows <= 2 * VM_T && cols % 8 == 0)) {
            vm_ins & I = add(VM_MM, K == 64, rows, K == 64 ? 2 : 4);
            I.p[0]     = (uint64_t) (uintptr_t) n->data;
            I.p[1]     = (uint64_t) (uintptr_t) A->data;
            I.p[2]     = (uint64_t) (uintptr_t) B->data;
            I.ip[0]    = (int32_t) K;
            I.ip[1]    = (int32_t) cols;
            I.ip[2]    = (int32_t) A->nb[1];
            I.ip[3]    = (int32_t) B->nb[1];
            I.ip[4]    = (int32_t) rows;
            m().wr     = { rng(n) };
            m().rd     = { rng(A), rng(B) };
            return true;
        }
        return fail("mul_mat form");
    }
};

// ---- fused chains ---------------------------------------------------------------------------------------------

struct vm_macro {
    vm_enc           E;
    std::vector<int> nodes;     // the chain, in graph order
    std::vector<int> deferred;  // nodes inside the chain's span that run right after it instead
    int              out2 = -1;
};

struct vm_planner {
    const ggml_cgraph *      g;
    const std::vector<int> & nodes;  // compute nodes in order
    vm_state &               S;
    dpct::queue_ptr          q;

    const ggml_tensor * at(size_t qi) const { return qi < nodes.size() ? g->nodes[nodes[qi]] : nullptr; }

    std::map<std::string, int> * why = nullptr;  // GGML_SYCL_VM_DEBUG=2: where chains did not match
    bool nope(const char * w) const {
        if (why) {
            (*why)[w]++;
        }
        return false;
    }

    // the nodes between the first and the last of a chain that are not part of it must not write what the fused
    // instruction (run at the last node) reads, nor read what the chain's earlier nodes would have written
    bool between_ok(size_t q0, size_t q1, const std::set<const ggml_tensor *> & chain, const std::vector<vm_range> & reads,
                    const std::vector<vm_range> & early_writes) const {
        for (size_t qi = q0; qi <= q1; ++qi) {
            const ggml_tensor * n = at(qi);
            if (chain.count(n)) {
                continue;
            }
            const vm_range w = rng(n);
            for (const vm_range & r : reads) {
                if (overlap(w, r)) {
                    return false;
                }
            }
            for (int s = 0; s < GGML_MAX_SRC && n->src[s]; ++s) {
                const vm_range r = rng(n->src[s]);
                for (const vm_range & e : early_writes) {
                    if (overlap(r, e)) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    // Like between_ok, for a chain whose inputs may be overwritten inside its span (the graph allocator reuses a buffer
    // once its last reader is past: the next layer's state copy lands on this layer's). Such a node, and every
    // non-chain node after it, moves behind the fused instruction when that changes nothing: it makes no chain input,
    // does not read or overwrite the chain's outputs, and the VM can run it.
    bool between_plan(size_t q0, size_t q1, const std::set<const ggml_tensor *> & chain, const std::vector<vm_range> & reads,
                      const std::vector<vm_range> & early_writes, const std::vector<vm_range> & writes, std::vector<int> & deferred) const {
        bool defer = false;
        for (size_t qi = q0; qi <= q1; ++qi) {
            const ggml_tensor * n = at(qi);
            if (chain.count(n)) {
                continue;
            }
            bool produces = false;
            for (const ggml_tensor * c : chain) {
                for (int s = 0; s < GGML_MAX_SRC && c->src[s]; ++s) {
                    produces = produces || is_of(c->src[s], n);
                }
            }
            const vm_range w = rng(n);
            bool clobbers = false, needs_early = false;
            for (const vm_range & r : reads) {
                clobbers = clobbers || (overlap(w, r) && !(produces && r.lo >= w.lo && r.hi <= w.hi));
            }
            for (int s = 0; s < GGML_MAX_SRC && n->src[s]; ++s) {
                for (const vm_range & e : early_writes) {
                    needs_early = needs_early || overlap(rng(n->src[s]), e);
                }
            }
            if (!defer && !clobbers && !needs_early) {
                continue;
            }
            if (produces) {
                return false;
            }
            defer = true;
            for (const vm_range & o : writes) {
                if (overlap(w, o)) {
                    return false;
                }
                for (int s = 0; s < GGML_MAX_SRC && n->src[s]; ++s) {
                    if (overlap(rng(n->src[s]), o) && !std::count_if(early_writes.begin(), early_writes.end(), [&](const vm_range & e) {
                            return e.lo == o.lo && e.hi == o.hi;
                        })) {
                        return false;
                    }
                }
            }
            vm_enc E;
            bool   elide = false;
            if (!E.encode(g, nodes[qi], nullptr, elide) || elide) {
                return false;
            }
            deferred.push_back(nodes[qi]);
        }
        return true;
    }

    // the taps of a short convolution rearranged for VM_CONVW: [3 C] (w[4c + 0..2]) then [C] (w[4c + 3])
    const float * conv_taps(const ggml_tensor * w) {
        auto it = S.conv_taps.find(w->data);
        if (it != S.conv_taps.end()) {
            return it->second;
        }
        const int64_t C   = w->ne[1];
        float *       d   = sycl::malloc_device<float>(4 * C + 64, *S.upq);
        const float * src = (const float *) w->data;
        S.upq->parallel_for(sycl::range<1>(C), [=](sycl::id<1> id) {
            const int64_t c = id[0];
            d[3 * c + 0]    = src[4 * c + 0];
            d[3 * c + 1]    = src[4 * c + 1];
            d[3 * c + 2]    = src[4 * c + 2];
            d[3 * C + c]    = src[4 * c + 3];
        }).wait();
        S.conv_taps[w->data] = d;
        return d;
    }

    // CONCAT(past[3, C], cur^T) CPY(view rows 1..3 -> state) .. SSM_CONV(., w) [ADD(cur, .) SCALE] [ADD(resid, .)]
    bool convw(size_t q0, vm_macro & M) {
        const ggml_tensor * cc = at(q0);
        if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || !cont_f32(cc) || cc->ne[0] != 4 || cc->ne[2] != 1 ||
            cc->ne[3] != 1) {
            return nope("convw 1");
        }
        const int64_t       C    = cc->ne[1];
        const ggml_tensor * past = cc->src[0];
        const ggml_tensor * xt   = cc->src[1];
        if (!vm_enc::fast_ok(C) || !small_f32(past) || !small_f32(xt) || past->ne[0] != 3 || past->ne[1] != C || past->ne[2] != 1 ||
            past->nb[0] != 4 || past->nb[1] != 12 || xt->ne[0] != 1 || xt->ne[1] != C || xt->ne[2] != 1 || xt->nb[1] != 4) {
            return nope("convw 2");
        }
        const ggml_tensor * cpy = at(q0 + 1);
        if (!cpy || cpy->op != GGML_OP_CPY || !is_of(cpy->src[0], cc) || cpy->src[0]->ne[0] != 3 || cpy->src[0]->ne[1] != C ||
            cpy->src[0]->nb[0] != 4 || cpy->src[0]->nb[1] != 16 || (const char *) cpy->src[0]->data != (const char *) cc->data + 4 ||
            !cont_f32(cpy) || ggml_nelements(cpy) != 3 * C) {
            return nope("convw 3");
        }
        size_t qc = 0;
        for (size_t qi = q0 + 2; qi < q0 + 48 && qi < nodes.size(); ++qi) {
            if (at(qi)->op == GGML_OP_SSM_CONV && at(qi)->src[0] == cc) {
                qc = qi;
                break;
            }
        }
        if (!qc) {
            return nope("convw 4");
        }
        const ggml_tensor * conv = at(qc);
        const ggml_tensor * w    = conv->src[1];
        if (w->op != GGML_OP_NONE || w->view_src || !cont_f32(w) || w->ne[0] != 4 || w->ne[1] != C || ggml_nelements(w) != 4 * C ||
            !cont_f32(conv) || conv->ne[0] != C || ggml_nelements(conv) != C) {
            return nope("convw 5");
        }
        std::set<const ggml_tensor *> chain = { cc, cpy, conv };
        std::vector<int>              idx   = { nodes[q0], nodes[q0 + 1], nodes[qc] };
        const ggml_tensor *           out   = conv;
        size_t                        ql    = qc;
        int                           cf    = 0;
        float                         f0    = 1.0f;
        const ggml_tensor *           r2    = nullptr;
        // (cur + conv) * s
        const ggml_tensor * ad = at(ql + 1);
        if (ad && ad->op == GGML_OP_ADD && is_of(ad->src[1], out) && ad->src[0]->data == xt->data && cont_f32(ad) && ggml_nelements(ad) == C &&
            cont_f32(ad->src[0])) {
            const ggml_tensor * sc = at(ql + 2);
            float               bias = 0.0f;
            if (sc) {
                memcpy(&bias, (const float *) sc->op_params + 1, sizeof(float));
            }
            if (sc && sc->op == GGML_OP_SCALE && sc->src[0] == ad && bias == 0.0f && cont_f32(sc) && ggml_nelements(sc) == C) {
                memcpy(&f0, sc->op_params, sizeof(float));
                cf |= 4;
                chain.insert(ad);
                chain.insert(sc);
                idx.push_back(nodes[ql + 1]);
                idx.push_back(nodes[ql + 2]);
                out = sc;
                ql += 2;
                // resid + that
                const ggml_tensor * a2 = at(ql + 1);
                if (a2 && a2->op == GGML_OP_ADD && cont_f32(a2) && ggml_nelements(a2) == C) {
                    const ggml_tensor * other = is_of(a2->src[1], out) ? a2->src[0] : is_of(a2->src[0], out) ? a2->src[1] : nullptr;
                    if (other && cont_f32(other) && ggml_nelements(other) == C && !is_of(other, out)) {
                        r2 = other;
                        cf |= 2;
                        chain.insert(a2);
                        idx.push_back(nodes[ql + 1]);
                        out = a2;
                        ql += 1;
                    }
                }
            }
        }
        for (const ggml_tensor * t : chain) {
            if (t != out && t != cpy && !users_inside(g, t, chain)) {
                return nope("convw 6");
            }
        }
        const vm_range r_past = rng(past->data, 12 * C), r_cur = rng(xt->data, 4 * C), r_state = rng(cpy->data, 12 * C),
                       r_out = rng(out->data, 4 * C);
        std::vector<vm_range> reads = { r_past, r_cur };
        if (r2) {
            reads.push_back(rng(r2->data, 4 * C));
        }
        if (!between_plan(q0, ql, chain, reads, { r_state }, { r_out, r_state }, M.deferred)) {
            return nope("convw 7");
        }
        // the output may be one of the element-wise inputs in place, nothing else may overlap
        if (overlap(r_out, r_past) || overlap(r_out, r_state) || overlap(r_state, r_past) || overlap(r_state, r_cur) ||
            (overlap(r_out, r_cur) && out->data != xt->data) || (r2 && overlap(r_state, rng(r2->data, 4 * C))) ||
            (r2 && overlap(r_out, rng(r2->data, 4 * C)) && out->data != r2->data)) {
            return nope("convw 8");
        }
        const int ch = vm_chunk(C);
        vm_ins &  I  = M.E.add(VM_CONVW, 0, C, ch);
        I.p[0]       = (uint64_t) (uintptr_t) out->data;
        I.p[1]       = (uint64_t) (uintptr_t) xt->data;
        I.p[2]       = (uint64_t) (uintptr_t) conv_taps(w);
        I.p[3]       = (uint64_t) (uintptr_t) past->data;
        I.ip[0]      = cf;
        I.fp[0]      = f0;
        set_ptr(I, 4, cpy->data);
        set_ptr(I, 6, r2 ? r2->data : nullptr);
        M.E.m().wr   = { rng(out->data, 4 * C, ch), r_state };
        M.E.m().rd   = { rng(xt->data, 4 * C, ch), r_past };
        if (r2) {
            M.E.m().rd.push_back(rng(r2->data, 4 * C, ch));
        }
        M.E.m().leaves = true;
        M.nodes        = idx;
        M.out2         = nodes[q0 + 1];
        return true;
    }

    // SCALE(g) TANH SCALE SIGMOID(g) MUL SCALE(u) TANH SCALE MUL, g and u row-strided views; mprev (optional): the
    // MUL(mm, scale[1, nu]) both are views of (the expert scale), folded in when nothing else reads it
    bool situ(size_t q0, const ggml_tensor * mprev, vm_macro & M) {
        const ggml_tensor * n[9];
        for (int k = 0; k < 9; ++k) {
            n[k] = at(q0 + k);
            if (!n[k]) {
                return false;
            }
        }
        auto unary = [](const ggml_tensor * t, ggml_unary_op u) { return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == u; };
        auto bias  = [](const ggml_tensor * t) {
            float b;
            memcpy(&b, (const float *) t->op_params + 1, sizeof(float));
            return b;
        };
        auto scale = [](const ggml_tensor * t) {
            float s;
            memcpy(&s, t->op_params, sizeof(float));
            return s;
        };
        if (n[0]->op != GGML_OP_SCALE || !unary(n[1], GGML_UNARY_OP_TANH) || n[2]->op != GGML_OP_SCALE ||
            !unary(n[3], GGML_UNARY_OP_SIGMOID) || n[4]->op != GGML_OP_MUL || n[5]->op != GGML_OP_SCALE ||
            !unary(n[6], GGML_UNARY_OP_TANH) || n[7]->op != GGML_OP_SCALE || n[8]->op != GGML_OP_MUL) {
            return false;
        }
        const ggml_tensor * gate = n[0]->src[0];
        const ggml_tensor * up   = n[5]->src[0];
        if (n[1]->src[0] != n[0] || n[2]->src[0] != n[1] || n[3]->src[0] != gate || n[4]->src[0] != n[2] || n[4]->src[1] != n[3] ||
            n[6]->src[0] != n[5] || n[7]->src[0] != n[6] || n[8]->src[0] != n[4] || n[8]->src[1] != n[7]) {
            return false;
        }
        if (!small_f32(gate) || !small_f32(up) || !same_shape(gate, up) || !same_shape(gate, n[8]) || !cont_f32(n[8]) || gate->nb[0] != 4 ||
            up->nb[0] != 4 || gate->nb[1] != up->nb[1] || gate->ne[0] % 64 != 0 || gate->ne[2] != 1 || gate->ne[3] != 1 ||
            bias(n[0]) != 0.0f || bias(n[2]) != 0.0f || bias(n[5]) != 0.0f || bias(n[7]) != 0.0f) {
            return false;
        }
        std::set<const ggml_tensor *> chain;
        std::vector<int>              idx;
        const ggml_tensor *           pre  = nullptr;  // per-row scale
        const char *                  gptr = (const char *) gate->data;
        const char *                  uptr = (const char *) up->data;
        vm_range                      r_src;
        if (mprev) {
            const ggml_tensor * mm = mprev->src[0];
            const ggml_tensor * sc = mprev->src[1];
            if (gate->view_src != mprev || up->view_src != mprev || !cont_f32(mm) || !cont_f32(mprev) || !same_shape(mm, mprev) ||
                !small_f32(sc) || sc->ne[0] != 1 || sc->ne[1] != gate->ne[1] || sc->ne[2] != 1 || sc->ne[3] != 1) {
                return false;
            }
            pre  = sc;
            gptr = (const char *) mm->data + (gptr - (const char *) mprev->data);
            uptr = (const char *) mm->data + (uptr - (const char *) mprev->data);
            chain.insert(mprev);
            idx.push_back(nodes[q0 - 1]);
            r_src = rng(mm);
        } else {
            const char * lo = std::min(gptr, uptr);
            r_src           = rng(lo, std::max(gptr, uptr) - lo + (gate->ne[1] - 1) * (int64_t) gate->nb[1] + 4 * gate->ne[0]);
        }
        for (int k = 0; k < 9; ++k) {
            chain.insert(n[k]);
            idx.push_back(nodes[q0 + k]);
        }
        for (const ggml_tensor * t : chain) {
            if (t != n[8] && !users_inside(g, t, chain)) {
                return false;
            }
        }
        if (overlap(rng(n[8]), r_src) || (pre && overlap(rng(n[8]), rng(pre)))) {
            return false;
        }
        const int64_t ne = ggml_nelements(n[8]);
        vm_ins &      I  = M.E.add(VM_SITU, 0, ne, vm_chunk(ne));
        I.p[0]           = (uint64_t) (uintptr_t) n[8]->data;
        I.p[1]           = (uint64_t) (uintptr_t) gptr;
        I.p[2]           = (uint64_t) (uintptr_t) uptr;
        I.p[3]           = (uint64_t) (uintptr_t) (pre ? pre->data : nullptr);
        I.ip[0]          = (int32_t) gate->ne[0];
        I.ip[1]          = (int32_t) gate->nb[1];
        I.ip[3]          = pre ? (int32_t) pre->nb[1] : 0;
        I.fp[0]          = scale(n[0]);
        I.fp[1]          = scale(n[2]);
        I.fp[2]          = scale(n[5]);
        I.fp[3]          = scale(n[7]);
        M.E.m().wr       = { rng(n[8]) };
        M.E.m().rd       = { r_src };
        if (pre) {
            M.E.m().rd.push_back(rng(pre));
        }
        M.nodes = idx;
        return true;
    }

    // MUL(down[n, nu], w[1, nu]) ADD(view 0, view 1) ADD(., view 2) ...; dprev (optional): MUL(mm, scale[1, nu]) = down
    bool expert_sum(size_t q0, const ggml_tensor * dprev, vm_macro & M) {
        const ggml_tensor * mul = at(q0);
        if (mul->op != GGML_OP_MUL) {
            return false;
        }
        const ggml_tensor * down = mul->src[0];
        const ggml_tensor * w    = mul->src[1];
        const int64_t       nu   = down->ne[1];
        const int64_t       ne0  = down->ne[0];
        if (nu < 2 || nu > 8 || !small_f32(w) || w->ne[0] != 1 || w->ne[1] != nu || w->ne[2] != 1 || !cont_f32(down) || !cont_f32(mul) ||
            down->ne[2] != 1 || down->ne[3] != 1 || !vm_enc::fast_ok(ne0)) {
            return false;
        }
        std::set<const ggml_tensor *> chain = { mul };
        std::vector<int>              idx   = { nodes[q0] };
        auto slice_of = [&](const ggml_tensor * v) -> int64_t {
            if (v->op != GGML_OP_VIEW || v->view_src != mul || v->ne[0] != ne0 || ggml_nelements(v) != ne0 || v->nb[0] != 4) {
                return -1;
            }
            return v->view_offs % mul->nb[1] == 0 ? (int64_t) (v->view_offs / mul->nb[1]) : -1;
        };
        const ggml_tensor * prev = nullptr;
        for (int k = 1; k < nu; ++k) {
            const ggml_tensor * a = at(q0 + k);
            if (!a || a->op != GGML_OP_ADD || !cont_f32(a) || ggml_nelements(a) != ne0) {
                return false;
            }
            if (k == 1) {
                if (slice_of(a->src[0]) != 0 || slice_of(a->src[1]) != 1) {
                    return false;
                }
            } else if (a->src[0] != prev || slice_of(a->src[1]) != k) {
                return false;
            }
            chain.insert(a);
            idx.push_back(nodes[q0 + k]);
            prev = a;
        }
        const ggml_tensor * src = down;
        const ggml_tensor * w2  = nullptr;
        if (dprev) {
            const ggml_tensor * mm = dprev->src[0];
            const ggml_tensor * sc = dprev->src[1];
            if (dprev != down || !cont_f32(mm) || !same_shape(mm, dprev) || !small_f32(sc) || sc->ne[0] != 1 || sc->ne[1] != nu ||
                sc->ne[2] != 1 || sc->ne[3] != 1) {
                return false;
            }
            src = mm;
            w2  = sc;
            chain.insert(dprev);
            idx.insert(idx.begin(), nodes[q0 - 1]);
        }
        for (const ggml_tensor * t : chain) {
            if (t != prev && !users_inside(g, t, chain)) {
                return false;
            }
        }
        // the output may be one of the slices in place
        const vm_range r_out = rng(prev), r_src = rng(src);
        if (overlap(r_out, r_src) && (((const char *) prev->data - (const char *) src->data) % (int64_t) src->nb[1]) != 0) {
            return false;
        }
        if (overlap(r_out, rng(w)) || (w2 && overlap(r_out, rng(w2)))) {
            return false;
        }
        M.E.wsum(prev->data, src->data, ne0, (int) nu, (int) src->nb[1], w, (int) w->nb[1], w2, w2 ? (int) w2->nb[1] : 0);
        M.nodes = idx;
        return true;
    }

    // PAD(bias[16, R]) .. MUL_MAT(., Rcur[16, cols]) .. [SUB(., sinks[1, cols])]: the relative-position table
    bool table(size_t q0, vm_macro & M) {
        const ggml_tensor * pad = at(q0);
        if (pad->op != GGML_OP_PAD || !vm_enc::pad_tail(pad) || pad->ne[0] != 16 || pad->ne[2] != 1 || pad->ne[3] != 1) {
            return false;
        }
        const ggml_tensor * src = pad->src[0];
        if (src->op != GGML_OP_NONE || src->view_src) {
            return false;  // a weight: it stays valid until the table is made
        }
        size_t qm = 0;
        for (size_t qi = q0 + 1; qi < q0 + 16 && qi < nodes.size(); ++qi) {
            if (at(qi)->op == GGML_OP_MUL_MAT && at(qi)->src[0] == pad) {
                qm = qi;
                break;
            }
        }
        if (!qm) {
            return false;
        }
        const ggml_tensor * mm = at(qm);
        const ggml_tensor * B  = mm->src[1];
        if (!vm_enc::mm16_ok(pad, B) || !cont_f32(mm) || mm->ne[0] != pad->ne[1] || mm->ne[1] != B->ne[1] || ggml_nelements(mm) != pad->ne[1] * B->ne[1]) {
            return false;
        }
        std::set<const ggml_tensor *> chain = { pad, mm };
        std::vector<int>              idx   = { nodes[q0], nodes[qm] };
        if (!users_inside(g, pad, chain)) {
            return false;
        }
        const ggml_tensor * out   = mm;
        const ggml_tensor * sinks = nullptr;
        size_t              ql    = qm;
        for (size_t qi = qm + 1; qi < qm + 3 && qi < nodes.size(); ++qi) {
            const ggml_tensor * sb = at(qi);
            if (sb->op == GGML_OP_SUB && is_of(sb->src[0], mm) && cont_f32(sb) && same_shape(sb, mm) && small_f32(sb->src[1]) &&
                sb->src[1]->ne[0] == 1 && sb->src[1]->ne[1] == mm->ne[1] && sb->src[1]->ne[2] == 1 && sb->src[1]->ne[3] == 1) {
                std::set<const ggml_tensor *> c2 = chain;
                c2.insert(sb);
                if (users_inside(g, mm, c2) && between_ok(qm, qi, c2, { rng(B) }, {}) && !overlap(rng(sb), rng(B)) &&
                    !overlap(rng(sb), rng(sb->src[1]))) {
                    chain = c2;
                    idx.push_back(nodes[qi]);
                    out   = sb;
                    sinks = sb->src[1];
                    ql    = qi;
                }
                break;
            }
        }
        if (overlap(rng(out), rng(B))) {
            return false;
        }
        (void) ql;
        M.E.mm16(out->data, src, src->ne[1], pad->ne[1], B, sinks);
        M.nodes = idx;
        return true;
    }
};

bool overlaps(const vm_range & a, const std::vector<vm_range> & v) {
    for (const vm_range & b : v) {
        if (a.lo < b.hi && b.lo < a.hi) {
            if (a.chunk && a.chunk == b.chunk && a.lo == b.lo && a.hi == b.hi) {
                continue;  // the same thread touches the same elements, in instruction order
            }
            return true;
        }
    }
    return false;
}

std::string vm_label(const vm_ins & I) {
    static const char * ops[] = { "EW", "COPY2D", "NORM1", "ROWS", "DOTS", "MM", "MM16", "CONV", "WSUM", "SETROWS", "GETROWS", "ARGSORT",
                                  "EWX", "BAR", "CONVW", "SITU" };
    static const char * ews[] = { "add", "sub", "mul", "div", "copy", "tanh", "sigmoid", "log", "clamp", "scale", "fill" };
    std::string         s     = ops[I.op];
    if (I.op == VM_EWX) {
        s += std::string(" ") + ews[I.sub] + (I.ip[0] ? " a" + std::to_string(I.ip[0]) : "") + (I.ip[3] > 1 ? " b" + std::to_string(I.ip[3]) : "");
    }
    if (I.op == VM_EW) {
        s += I.sub ? " mul" : (I.flags & FL_HAS_B) ? " add" : " scale";
    }
    if (I.op == VM_ROWS || I.op == VM_NORM1) {
        s += " " + std::to_string(I.sub);
    }
    if (I.op == VM_MM || I.op == VM_MM16 || I.op == VM_DOTS) {
        s += " K" + std::to_string(I.op == VM_DOTS ? I.n : I.ip[0]) + "x" + std::to_string(I.op == VM_DOTS ? I.ip[0] : I.n) + "x" + std::to_string(I.ip[1]);
    }
    if (I.op == VM_WSUM) {
        s += " x" + std::to_string(I.ip[0]);
    }
    if (I.op != VM_BAR) {
        s += " n" + std::to_string(I.n);
    }
    if (I.flags & (FL_FWD_A | FL_FWD_B)) {
        s += " fwd";
    }
    return s;
}

}  // namespace

void ggml_sycl_vm_prepare(ggml_backend_sycl_context & ctx, const ggml_cgraph * g) {
    vm_state &        S       = g_vm;
    static const int  prof_on = getenv("GGML_SYCL_VM_PROF") ? atoi(getenv("GGML_SYCL_VM_PROF")) : 0;
    S.active = false;
    S.stretches.clear();
    S.host.clear();
    S.units.clear();
    S.prof_lab.clear();
    if (!vm_enabled() || !decode_graph(g)) {
        return;
    }
    S.node_stretch.assign(g->n_nodes, -1);
    dpct::queue_ptr q = ctx.stream();
    if (!S.upq) {
        S.upq = new sycl::queue(q->get_context(), q->get_device(), sycl::property::queue::in_order{});
    }

    std::vector<int> nodes;  // compute nodes in order
    for (int i = 0; i < g->n_nodes; ++i) {
        const ggml_tensor * n = g->nodes[i];
        if (!is_view_or_noop(n) && (n->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            nodes.push_back(i);
        }
    }

    struct pstretch {
        int                  first, last;
        std::vector<vm_ins>  ins;
        std::vector<vm_meta> meta;
        std::vector<vm_unit> units;  // ins0 relative to the stretch
    };
    std::vector<pstretch>      ps;
    std::map<std::string, int> rejected;
    std::map<std::string, int> fused;
    std::vector<char>          consumed(g->n_nodes, 0);
    std::map<int, vm_macro>    pending;  // by the last node of the chain
    vm_planner                 P{ g, nodes, S, q };
    std::map<std::string, int> nomatch;
    if (vm_debug() >= 2) {
        P.why = &nomatch;
    }
    const int                  peep = vm_peep();
    int                        cur        = -1;  // open stretch
    int                        unit_open  = -1;  // a unit that started at an elided node
    auto open = [&](int i) {
        if (cur < 0) {
            ps.push_back({ i, i, {}, {}, {} });
            cur = (int) ps.size() - 1;
        }
        ps[cur].last      = i;
        S.node_stretch[i] = cur;
    };
    auto emit = [&](vm_enc & E, std::vector<int> ref, int out, int out2) {
        pstretch & st = ps[cur];
        st.units.push_back({ (int) st.ins.size(), (int) E.ins.size(), std::move(ref), out, out2 });
        st.ins.insert(st.ins.end(), E.ins.begin(), E.ins.end());
        st.meta.insert(st.meta.end(), E.meta.begin(), E.meta.end());
    };
    for (size_t qi = 0; qi < nodes.size(); ++qi) {
        const int           i = nodes[qi];
        const ggml_tensor * n = g->nodes[i];
        if (!consumed[i]) {
            // a fused chain that stays a kernel of its own
            const int span = ggml_sycl_ink_fuse_span(g, i);
            if (span >= 0) {
                while (qi + 1 < nodes.size() && nodes[qi + 1] <= span) {
                    ++qi;
                }
                cur = -1;
                continue;
            }
            // chains that become one instruction, run where their last node is
            vm_macro     M;
            const char * what = nullptr;
            if ((peep & 1) && n->op == GGML_OP_CONCAT && P.convw(qi, M)) {
                what = "conv window";
            } else if ((peep & 2) && n->op == GGML_OP_MUL && P.at(qi + 1) && P.at(qi + 1)->op == GGML_OP_SCALE && P.situ(qi + 1, n, M)) {
                what = "situ + expert scale";
            } else if ((peep & 2) && n->op == GGML_OP_SCALE && P.situ(qi, nullptr, M)) {
                what = "situ";
            } else if ((peep & 4) && n->op == GGML_OP_MUL && P.at(qi + 1) && P.at(qi + 1)->op == GGML_OP_MUL && P.expert_sum(qi + 1, n, M)) {
                what = "expert sum + scale";
            } else if ((peep & 4) && n->op == GGML_OP_MUL && P.expert_sum(qi, nullptr, M)) {
                what = "expert sum";
            } else if ((peep & 8) && n->op == GGML_OP_PAD && P.table(qi, M)) {
                what = "table";
            }
            if (what) {
                fused[what]++;
                for (int k : M.nodes) {
                    consumed[k] = 1;
                }
                for (int k : M.deferred) {
                    consumed[k] = 1;
                }
                pending[M.nodes.back()] = std::move(M);
            }
        }
        if (consumed[i]) {
            open(i);
            auto it = pending.find(i);
            if (it != pending.end()) {
                emit(it->second.E, it->second.nodes, i, it->second.out2);
                for (int d : it->second.deferred) {
                    vm_enc E2;
                    bool   el = false;
                    E2.encode(g, d, nullptr, el);
                    emit(E2, { d }, d, -1);
                }
                pending.erase(it);
            }
            continue;
        }
        vm_enc E;
        bool   elide = false;
        if (!E.encode(g, i, qi + 1 < nodes.size() ? g->nodes[nodes[qi + 1]] : nullptr, elide)) {
            if (vm_debug() >= 2) {
                rejected[std::string(ggml_op_desc(n)) + " (" + E.why + ")"]++;
            }
            cur = -1;
            continue;
        }
        open(i);
        if (elide) {
            unit_open = i;
        } else {
            std::vector<int> ref;
            if (unit_open >= 0) {
                ref.push_back(unit_open);
            }
            ref.push_back(i);
            unit_open = -1;
            emit(E, ref, i, -1);
        }
    }
    size_t total = 0;
    for (const pstretch & st : ps) {
        total += st.ins.size();
    }
    if (total == 0) {
        return;
    }

    // forwarding and barriers per stretch, then the final list
    const bool check = vm_check();
    int        n_bar = 0, n_fwd = 0;
    for (size_t si = 0; si < ps.size(); ++si) {
        pstretch & st = ps[si];
        vm_stretch fs{ st.first, st.last, (int) S.host.size(), 0, (int) S.units.size(), (int) st.units.size() };
        if (check) {
            // every unit runs as a kernel of its own
            for (vm_unit u : st.units) {
                u.ins0 += fs.ins0;
                S.units.push_back(u);
            }
            S.host.insert(S.host.end(), st.ins.begin(), st.ins.end());
            fs.n_ins = (int) st.ins.size();
            S.stretches.push_back(fs);
            continue;
        }
        std::vector<vm_range> rd, wr;  // since the last barrier
        for (size_t k = 0; k < st.ins.size(); ++k) {
            vm_ins &  I = st.ins[k];
            vm_meta & M = st.meta[k];
            if (k > 0 && st.meta[k - 1].leaves) {
                const vm_ins & Pv = st.ins[k - 1];
                const bool     pn = Pv.n == I.n && Pv.chunk == I.chunk && I.chunk <= VM_W && I.n % 64 == 0;
                if (pn && I.p[1] == Pv.p[0] &&
                    (I.op == VM_EW || I.op == VM_NORM1 || I.op == VM_SETROWS || I.op == VM_CONVW ||
                     (I.op == VM_EWX && I.ip[0] == 0 && I.sub != EW_FILL))) {
                    I.flags |= FL_FWD_A;
                }
                if (pn && I.p[2] == Pv.p[0] && ((I.op == VM_EW && (I.flags & FL_HAS_B)) || (I.op == VM_EWX && I.ip[3] == 1) || I.op == VM_DOTS)) {
                    I.flags |= FL_FWD_B;
                }
                n_fwd += (I.flags & (FL_FWD_A | FL_FWD_B)) != 0;
            }
            bool hz = false;
            for (const vm_range & r : M.rd) {
                hz = hz || overlaps(r, wr);
            }
            if (!M.inner) {
                for (const vm_range & w : M.wr) {
                    hz = hz || overlaps(w, rd) || overlaps(w, wr);
                }
            }
            if (hz && k > 0) {
                vm_ins B{};
                B.op    = VM_BAR;
                B.flags = FL_BAR;
                S.host.push_back(B);
                n_bar++;
                rd.clear();
                wr.clear();
            }
            if (M.inner) {
                rd.clear();
                wr.clear();
            } else {
                rd.insert(rd.end(), M.rd.begin(), M.rd.end());
            }
            wr.insert(wr.end(), M.wr.begin(), M.wr.end());
            S.host.push_back(I);
        }
        fs.n_ins   = (int) S.host.size() - fs.ins0;
        fs.n_units = 0;
        S.stretches.push_back(fs);
    }
    if (prof_on) {
        for (const vm_stretch & st : S.stretches) {
            std::map<int, int> seen;
            for (int k = st.ins0; k < st.ins0 + st.n_ins; ++k) {
                const vm_ins & I = S.host[k];
                if (prof_on == 2) {
                    const int key = I.op * 64 + I.sub;
                    S.prof_lab.push_back(vm_label(I).substr(0, 12) + (k == st.ins0 ? " first-in-stretch" : seen[key] ? " repeat" : " first-of-kind"));
                    seen[key]++;
                } else {
                    S.prof_lab.push_back(vm_label(I));
                }
            }
        }
    }

    // upload outside the main stream (it may be recording a SYCL graph); the kernel fetches up to 2 batches past the end
    S.cur = (S.cur + 1) % vm_state::NBUF;
    const size_t need = S.host.size() + 2 * VM_FETCH;
    S.host.resize(need);  // zeros
    if (S.cap[S.cur] < need) {
        if (S.buf[S.cur]) {
            sycl::free(S.buf[S.cur], *S.upq);
        }
        S.cap[S.cur] = need + need / 2;
        S.buf[S.cur] = sycl::malloc_device<vm_ins>(S.cap[S.cur], *S.upq);
    }
    S.upq->memcpy(S.buf[S.cur], S.host.data(), need * sizeof(vm_ins)).wait();
    S.host.resize(need - 2 * VM_FETCH);
    if (prof_on && S.prof_cap < need + S.stretches.size()) {
        if (S.prof) {
            sycl::free(S.prof, *S.upq);
        }
        S.prof_cap = 2 * (need + S.stretches.size());
        S.prof     = sycl::malloc_device<uint64_t>(S.prof_cap, *S.upq);
    }
    S.planned = g;
    S.active  = true;

    if (vm_debug() >= 3) {
        static int once = 0;
        if (once++ == 1) {
            for (const vm_stretch & st : S.stretches) {
                for (int k = st.ins0; k < st.ins0 + st.n_ins; ++k) {
                    const vm_ins & I = S.host[k];
                    fprintf(stderr, "ink-vm ins: s%d %-34s chunk %d p %llx %llx %llx %llx ip %d %d %d %d %d %d\n", (int) (&st - S.stretches.data()),
                            vm_label(I).c_str(), I.chunk, (unsigned long long) I.p[0], (unsigned long long) I.p[1], (unsigned long long) I.p[2],
                            (unsigned long long) I.p[3], I.ip[0], I.ip[1], I.ip[2], I.ip[3], I.ip[4], I.ip[5]);
                }
            }
        }
    }
    if (vm_debug()) {
        fprintf(stderr, "ink-vm: %zu stretches, %zu instructions (%d barriers), %d forwarded\n", S.stretches.size(), S.host.size(),
                n_bar, n_fwd);
        for (auto & kv : fused) {
            fprintf(stderr, "ink-vm:   fused: %4d x %s\n", kv.second, kv.first.c_str());
        }
        for (auto & kv : rejected) {
            fprintf(stderr, "ink-vm:   not taken: %4d x %s\n", kv.second, kv.first.c_str());
        }
        for (auto & kv : nomatch) {
            fprintf(stderr, "ink-vm:   no match: %4d x %s\n", kv.second, kv.first.c_str());
        }
    }
}

// GGML_SYCL_VM_CHECK: run the unit alone, then the regular kernels of its nodes, and compare the outputs
static void vm_check_unit(ggml_backend_sycl_context & ctx, const ggml_cgraph * g, const vm_unit & u,
                          bool (*compute)(ggml_backend_sycl_context &, ggml_tensor *)) {
    vm_state &      S = g_vm;
    dpct::queue_ptr q = ctx.stream();
    q->wait();
    struct region {
        ggml_tensor *     t;
        char *            base;
        size_t            nb;
        std::vector<char> before, a, b;
    };
    std::vector<region> rs;
    for (int o : { u.out, u.out2 }) {
        if (o < 0) {
            continue;
        }
        region r;
        r.t    = g->nodes[o];
        r.base = (char *) r.t->data;
        r.nb   = ggml_nbytes(r.t);
        if (r.t->op == GGML_OP_SET_ROWS) {
            int64_t row = 0;
            q->memcpy(&row, r.t->src[1]->data, sizeof(row)).wait();
            r.base += row * r.t->nb[1];
            r.nb = r.t->nb[1];
        }
        r.before.resize(r.nb);
        r.a.resize(r.nb);
        r.b.resize(r.nb);
        q->memcpy(r.before.data(), r.base, r.nb).wait();
        rs.push_back(std::move(r));
    }
    if (u.n_ins > 0) {
        // a copy of the unit's instructions padded for the batched fetch
        static vm_ins * tmp = nullptr;
        static size_t   cap = 0;
        const size_t    need = u.n_ins + 2 * VM_FETCH;
        if (cap < need) {
            if (tmp) {
                sycl::free(tmp, *S.upq);
            }
            cap = need + 64;
            tmp = sycl::malloc_device<vm_ins>(cap, *S.upq);
        }
        std::vector<vm_ins> h(S.host.begin() + u.ins0, S.host.begin() + u.ins0 + u.n_ins);
        h.resize(need);
        S.upq->memcpy(tmp, h.data(), need * sizeof(vm_ins)).wait();
        q->parallel_for(sycl::nd_range<1>(VM_T, VM_T), vm_kernel{ tmp, u.n_ins, nullptr }).wait();
    }
    for (region & r : rs) {
        q->memcpy(r.a.data(), r.base, r.nb).wait();
    }
    for (region & r : rs) {
        q->memcpy(r.base, r.before.data(), r.nb).wait();
    }
    for (int i : u.ref) {
        compute(ctx, g->nodes[i]);
    }
    q->wait();
    static long n_checked = 0, n_bad = 0;
    n_checked++;
    bool        bad  = false;
    std::string desc = u.n_ins ? vm_label(S.host[u.ins0 + u.n_ins - 1]) : "-";
    for (region & r : rs) {
        q->memcpy(r.b.data(), r.base, r.nb).wait();
        if (u.n_ins == 0) {
            continue;
        }
        ggml_tensor * out   = r.t;
        double        worst = 0;
        size_t        wi = 0, cnt = 0;
        if (out->type == GGML_TYPE_F32) {
            const float * fa = (const float *) r.a.data();
            const float * fb = (const float *) r.b.data();
            for (size_t e = 0; e < r.nb / 4; ++e) {
                const double d = std::fabs((double) fa[e] - fb[e]) / std::max(1.0, (double) std::fabs(fb[e]));
                if (!(d <= 2e-4)) {
                    cnt++;
                    if (!(d <= worst)) {
                        worst = std::isfinite(d) ? d : 1e30;
                        wi    = e;
                    }
                }
            }
            if (cnt) {
                fprintf(stderr, "ink-vm check: %s %s [%lld,%lld,%lld] (%s, %zu nodes): %zu / %zu differ, worst at %zu: vm %g ref %g\n",
                        ggml_op_desc(out), out->name, (long long) out->ne[0], (long long) out->ne[1], (long long) out->ne[2],
                        desc.c_str(), u.ref.size(), cnt, r.nb / 4, wi, fa[wi], fb[wi]);
            }
        } else if (out->type == GGML_TYPE_Q8_0) {
            // block: f16 scale, 32 int8; compare the dequantized values
            for (size_t blk = 0; blk < r.nb / 34; ++blk) {
                const char * pa = r.a.data() + 34 * blk;
                const char * pb = r.b.data() + 34 * blk;
                ggml_fp16_t  ha, hb;
                memcpy(&ha, pa, 2);
                memcpy(&hb, pb, 2);
                const float da = GGML_FP16_TO_FP32(ha), db = GGML_FP16_TO_FP32(hb);
                for (int j = 0; j < 32; ++j) {
                    const double va = da * (int8_t) pa[2 + j], vb = db * (int8_t) pb[2 + j];
                    if (std::fabs(va - vb) > 1.01 * db + 1e-6) {
                        cnt++;
                        worst = std::max(worst, std::fabs(va - vb));
                    }
                }
            }
            if (cnt) {
                fprintf(stderr, "ink-vm check: %s q8_0 row: %zu values differ, worst %g\n", ggml_op_desc(out), cnt, worst);
            }
        } else {
            cnt = memcmp(r.a.data(), r.b.data(), r.nb) != 0;
            if (cnt) {
                fprintf(stderr, "ink-vm check: %s %s (%s): bytes differ\n", ggml_op_desc(out), ggml_type_name(out->type), desc.c_str());
            }
        }
        bad = bad || cnt != 0;
    }
    n_bad += bad;
    if (n_checked % 5000 == 0) {
        fprintf(stderr, "ink-vm check: %ld units checked, %ld differ\n", n_checked, n_bad);
    }
}

int ggml_sycl_vm_node(ggml_backend_sycl_context & ctx, const ggml_cgraph * g, int i,
                      bool (*compute)(ggml_backend_sycl_context &, ggml_tensor *)) {
    vm_state & S = g_vm;
    if (!S.active || S.planned != g || i >= (int) S.node_stretch.size()) {
        return -1;
    }
    const int s = S.node_stretch[i];
    if (s < 0) {
        return -1;
    }
    const vm_stretch & st = S.stretches[s];
    if (i != st.first) {
        return 0;
    }
    if (vm_check()) {
        for (int u = st.unit0; u < st.unit0 + st.n_units; ++u) {
            vm_check_unit(ctx, g, S.units[u], compute);
        }
        return 1;
    }
    const vm_ins * ins = S.buf[S.cur] + st.ins0;
    const int      n   = st.n_ins;
    if (n > 0) {
        if (S.prof) {
            ctx.stream()->parallel_for(sycl::nd_range<1>(VM_T, VM_T), vm_kernel_t<true>{ ins, n, S.prof + st.ins0 + s });
        } else {
            ctx.stream()->parallel_for(sycl::nd_range<1>(VM_T, VM_T), vm_kernel{ ins, n, nullptr });
        }
    }
    return 1;
}

// GGML_SYCL_VM_PROF: after a graph compute (direct or a replay), the ticks of each instruction of its stretches
void ggml_sycl_vm_prof_collect(ggml_backend_sycl_context & ctx) {
    vm_state &       S       = g_vm;
    static const int prof_on = getenv("GGML_SYCL_VM_PROF") ? atoi(getenv("GGML_SYCL_VM_PROF")) : 0;
    if (!prof_on || !S.active || !S.prof || S.prof_lab.empty()) {
        return;
    }
    ctx.stream()->wait();
    std::vector<uint64_t> t(S.host.size() + S.stretches.size());
    S.upq->memcpy(t.data(), S.prof, t.size() * sizeof(uint64_t)).wait();
    bool ok = true;
    // layout: stretch s uses entries [ins0 + s, ins0 + s + n_ins]
    for (size_t si = 0; si < S.stretches.size() && ok; ++si) {
        const vm_stretch & st   = S.stretches[si];
        const size_t       base = st.ins0 + si;
        for (int k = 0; k < st.n_ins; ++k) {
            const uint64_t a = t[base + k], b = t[base + k + 1];
            if (b < a || b - a > 100000000ull) {
                ok = false;
                break;
            }
            auto & acc = S.prof_acc[S.prof_lab[st.ins0 + k]];
            acc.first += (double) (b - a);
            acc.second++;
        }
    }
    if (ok && ++S.prof_graphs % 64 == 0) {
        std::vector<std::pair<double, std::string>> v;
        double                                      tot = 0;
        for (auto & kv : S.prof_acc) {
            v.push_back({ kv.second.first, kv.first });
            tot += kv.second.first;
        }
        std::sort(v.rbegin(), v.rend());
        fprintf(stderr, "ink-vm prof: %ld graphs, %.2f Mticks per graph in stretches\n", S.prof_graphs, tot / S.prof_graphs / 1e6);
        for (size_t q = 0; q < v.size() && q < 110; ++q) {
            const auto & a = S.prof_acc[v[q].second];
            fprintf(stderr, "ink-vm prof:   %-44s %6.1f%% %7.1f per graph %8.0f ticks each\n", v[q].second.c_str(),
                    100.0 * v[q].first / tot, (double) a.second / S.prof_graphs, v[q].first / a.second);
        }
        S.prof_acc.clear();
        S.prof_graphs = 0;
    }
}

bool ggml_sycl_vm_active() {
    return g_vm.active;
}

int ggml_sycl_vm_first(const ggml_cgraph * g, int i) {
    vm_state & S = g_vm;
    if (!S.active || S.planned != g || i >= (int) S.node_stretch.size() || S.node_stretch[i] < 0) {
        return -1;
    }
    return S.stretches[S.node_stretch[i]].first == i ? 1 : 0;
}
