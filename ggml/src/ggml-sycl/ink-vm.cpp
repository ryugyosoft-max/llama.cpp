// [a770] Decode megakernel, see ink-vm.hpp.
//
// A stretch is a run of consecutive compute nodes that the VM supports (views and no-ops in between are free). Its
// nodes become instructions; one persistent kernel of VM_NWG x VM_WGS work-items runs them in graph order. Before an
// instruction that reads memory written since the last barrier, or writes memory read or written since then, the
// work-groups meet at a grid barrier (sense-counting, all work-groups resident: VM_NWG is the number of Xe cores).
// The instructions of all stretches of a graph are uploaded once per compute through a separate queue (outside SYCL
// graph recording), into one of a few rotating device buffers.

#include "ink-vm.hpp"
#include "ggml-impl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>
#include <map>
#include <string>

namespace {

constexpr int VM_NWG = 32;   // work-groups: one per Xe core of the A770
constexpr int VM_WGS = 1024;  // work-items per work-group
constexpr int VM_SG  = 16;
#ifndef VM_BACKOFF
#define VM_BACKOFF 64
#endif

enum vm_op : int32_t {
    VM_BIN,       // ip0: 0 add 1 sub 2 mul 3 div; src1 broadcast
    VM_UNARY,     // ip0: 0 tanh 1 sigmoid 2 log 3 clamp(fp0, fp1) 4 scale fp0*x + fp1
    VM_FILL,      // fp0
    VM_COPY,      // element order of src to dst (cont, cpy), f32/i32 -> f32
    VM_CONCAT,    // ip0 dim
    VM_REPEAT,
    VM_PAD,       // ip0..3 left pads
    VM_GET_ROWS,  // f32 rows by i32
    VM_SSM_CONV,
    VM_SET_ROWS,  // f32 rows -> q8_0 / f16 / f32 rows by i64; ip0 dst type
    VM_RMS_NORM,  // fp0 eps
    VM_L2_NORM,   // fp0 eps
    VM_SOFT_MAX,  // fp0 scale
    VM_SUM_ROWS,
    VM_ARGSORT,   // ip0 order (0 asc)
    VM_MUL_MAT,   // ip0: src0 type 0 f32 1 bf16; ip1: 1 = a work-group per output (long K)
};

struct vm_tensor {
    char *  data;
    int32_t ne[4];
    int32_t nb[4];  // the extent of every tensor but a SET_ROWS destination fits 31 bits (checked when encoding)
};

struct vm_ins {
    int32_t   op;
    int32_t   barrier;  // before this instruction: 1 work-group barrier (narrow after narrow), 2 grid barrier
    int32_t   narrow;   // run by work-group 0 alone (small work, no grid barrier needed around narrow chains)
    int32_t   pad_;
    int32_t   ip[6];
    float     fp[4];
    vm_tensor t[4];     // dst, src0, src1, src2
};

struct vm_stretch {
    int first, last;  // node indices
    int ins0, n_ins;  // instruction range
};

struct vm_state {
    std::vector<vm_stretch> stretches;
    std::vector<int>        node_stretch;  // per node: stretch index or -1
    std::vector<vm_ins>     host;
    static constexpr int    NBUF = 4;
    vm_ins *                buf[NBUF]  = {};
    size_t                  cap[NBUF]  = {};
    int                     cur        = 0;
    uint32_t *              bar        = nullptr;
    sycl::queue *           upq        = nullptr;
    const ggml_cgraph *     planned    = nullptr;
    uint64_t *              prof       = nullptr;  // [n_ins + n_stretches]
    size_t                  prof_cap   = 0;
    std::vector<std::string> prof_lab;               // per instruction of the last profiled graph
    std::map<std::string, std::pair<double, long>> prof_acc;
    long                    prof_graphs = 0;
    bool                    active     = false;
};

vm_state g_vm;

bool vm_enabled() {
    static const bool on = getenv("GGML_SYCL_VM") && atoi(getenv("GGML_SYCL_VM"));
    return on;
}

bool is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_VIEW ||
           t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

bool f32_strided(const ggml_tensor * t) {
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32) {
        return false;
    }
    for (int d = 0; d < 4; ++d) {
        if (t->nb[d] % 4 != 0 || t->ne[d] > INT32_MAX) {
            return false;
        }
    }
    return ggml_nelements(t) < INT32_MAX;
}

bool same_shape(const ggml_tensor * a, const ggml_tensor * b) {
    return a->ne[0] == b->ne[0] && a->ne[1] == b->ne[1] && a->ne[2] == b->ne[2] && a->ne[3] == b->ne[3];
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

// whether node n runs in the VM; fills the instruction when ins != nullptr
bool vm_encode(const ggml_tensor * n, vm_ins * ins) {
    vm_ins I{};
    bool   fits = true;
    auto   set  = [&](int k, const ggml_tensor * t) {
        I.t[k].data = (char *) t->data;
        int64_t ext = 0;
        for (int d = 0; d < 4; ++d) {
            I.t[k].ne[d] = (int32_t) t->ne[d];
            I.t[k].nb[d] = (int32_t) t->nb[d];
            fits         = fits && t->nb[d] < INT32_MAX;
            ext += (t->ne[d] - 1) * (int64_t) t->nb[d];
        }
        fits = fits && (ext < INT32_MAX || (k == 0 && n->op == GGML_OP_SET_ROWS));
    };
    const ggml_tensor * s0 = n->src[0];
    const ggml_tensor * s1 = n->src[1];
    if (n->type != GGML_TYPE_F32 && !(n->op == GGML_OP_SET_ROWS || n->op == GGML_OP_ARGSORT)) {
        return false;
    }
    if (n->op != GGML_OP_SET_ROWS && !f32_strided(n)) {
        return false;
    }
    switch (n->op) {
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32 || !f32_strided(s0) || !f32_strided(s1) ||
                !same_shape(n, s0)) {
                return false;
            }
            for (int d = 0; d < 4; ++d) {
                if (s1->ne[d] == 0 || s0->ne[d] % s1->ne[d] != 0) {
                    return false;
                }
            }
            I.op    = VM_BIN;
            I.ip[0] = n->op == GGML_OP_ADD ? 0 : n->op == GGML_OP_SUB ? 1 : n->op == GGML_OP_MUL ? 2 : 3;
            set(1, s0);
            set(2, s1);
            break;
        case GGML_OP_UNARY: {
            const ggml_unary_op u = ggml_get_unary_op(n);
            if ((u != GGML_UNARY_OP_TANH && u != GGML_UNARY_OP_SIGMOID) || s0->type != GGML_TYPE_F32 ||
                !f32_strided(s0) || !same_shape(n, s0)) {
                return false;
            }
            I.op    = VM_UNARY;
            I.ip[0] = u == GGML_UNARY_OP_TANH ? 0 : 1;
            set(1, s0);
            break;
        }
        case GGML_OP_LOG:
        case GGML_OP_CLAMP:
        case GGML_OP_SCALE:
            if (s0->type != GGML_TYPE_F32 || !f32_strided(s0) || !same_shape(n, s0)) {
                return false;
            }
            I.op    = VM_UNARY;
            I.ip[0] = n->op == GGML_OP_LOG ? 2 : n->op == GGML_OP_CLAMP ? 3 : 4;
            memcpy(&I.fp[0], (const float *) n->op_params + 0, sizeof(float));
            memcpy(&I.fp[1], (const float *) n->op_params + 1, sizeof(float));
            set(1, s0);
            break;
        case GGML_OP_FILL:
            I.op = VM_FILL;
            memcpy(&I.fp[0], (const float *) n->op_params + 0, sizeof(float));
            break;
        case GGML_OP_CONT:
        case GGML_OP_CPY:
        case GGML_OP_DUP:
            if ((s0->type != GGML_TYPE_F32 && s0->type != GGML_TYPE_I32) || !f32_strided(s0) ||
                ggml_nelements(s0) != ggml_nelements(n)) {
                return false;
            }
            if (n->op == GGML_OP_CPY && (s1->type != GGML_TYPE_F32 || !f32_strided(s1))) {
                return false;
            }
            I.op    = VM_COPY;
            I.ip[0] = s0->type == GGML_TYPE_I32;
            set(1, s0);
            break;
        case GGML_OP_CONCAT:
            if (s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32 || !f32_strided(s0) || !f32_strided(s1)) {
                return false;
            }
            I.op    = VM_CONCAT;
            I.ip[0] = ggml_get_op_params_i32(n, 0);
            set(1, s0);
            set(2, s1);
            break;
        case GGML_OP_REPEAT:
            if (s0->type != GGML_TYPE_F32 || !f32_strided(s0)) {
                return false;
            }
            I.op = VM_REPEAT;
            set(1, s0);
            break;
        case GGML_OP_PAD:
            if (s0->type != GGML_TYPE_F32 || !f32_strided(s0) || ggml_get_op_params_i32(n, 8) != 0) {
                return false;
            }
            I.op = VM_PAD;
            for (int d = 0; d < 4; ++d) {
                I.ip[d] = ggml_get_op_params_i32(n, 2 * d);
            }
            set(1, s0);
            break;
        case GGML_OP_GET_ROWS:
            if (s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_I32 || !f32_strided(s0) || !f32_strided(s1)) {
                return false;
            }
            I.op = VM_GET_ROWS;
            set(1, s0);
            set(2, s1);
            break;
        case GGML_OP_SSM_CONV:
            if (s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32 || !f32_strided(s0) || !f32_strided(s1)) {
                return false;
            }
            I.op = VM_SSM_CONV;
            set(1, s0);
            set(2, s1);
            break;
        case GGML_OP_SET_ROWS:
            if (s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_I64 || !f32_strided(s0) ||
                (n->type != GGML_TYPE_Q8_0 && n->type != GGML_TYPE_F16 && n->type != GGML_TYPE_F32) ||
                (n->type == GGML_TYPE_Q8_0 && n->ne[0] % QK8_0 != 0) || s1->nb[0] != 8) {
                return false;
            }
            I.op    = VM_SET_ROWS;
            I.ip[0] = n->type == GGML_TYPE_Q8_0 ? 0 : n->type == GGML_TYPE_F16 ? 1 : 2;
            set(1, s0);
            set(2, s1);
            break;
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
        case GGML_OP_SUM_ROWS:
            if (s0->type != GGML_TYPE_F32 || !f32_strided(s0)) {
                return false;
            }
            if (s0->ne[0] > 4 * VM_WGS) {
                return false;
            }
            I.op = n->op == GGML_OP_RMS_NORM ? VM_RMS_NORM : n->op == GGML_OP_L2_NORM ? VM_L2_NORM : VM_SUM_ROWS;
            memcpy(&I.fp[0], n->op_params, sizeof(float));
            I.ip[1] = s0->ne[0] <= 8 * VM_SG && ggml_nrows(s0) >= 4;  // a sub-group per row
            set(1, s0);
            break;
        case GGML_OP_SOFT_MAX: {
            float mb;
            memcpy(&mb, (const float *) n->op_params + 1, sizeof(float));
            if (s0->type != GGML_TYPE_F32 || !f32_strided(s0) || n->src[1] || n->src[2] || mb != 0.0f) {
                return false;
            }
            if (s0->ne[0] > 4 * VM_WGS) {
                return false;
            }
            I.op = VM_SOFT_MAX;
            memcpy(&I.fp[0], n->op_params, sizeof(float));
            I.ip[1] = s0->ne[0] <= 8 * VM_SG && ggml_nrows(s0) >= 4;
            set(1, s0);
            break;
        }
        case GGML_OP_ARGSORT:
            if (n->type != GGML_TYPE_I32 || s0->type != GGML_TYPE_F32 || !f32_strided(s0) || s0->ne[0] > 8 * VM_SG ||
                !f32_strided(n)) {
                return false;
            }
            I.op    = VM_ARGSORT;
            I.ip[0] = ggml_get_op_params_i32(n, 0);
            set(1, s0);
            break;
        case GGML_OP_MUL_MAT: {
            if ((s0->type != GGML_TYPE_F32 && s0->type != GGML_TYPE_BF16) || s1->type != GGML_TYPE_F32 ||
                !f32_strided(s1) || s0->ne[2] == 0 || s0->ne[3] == 0 || s1->ne[2] % s0->ne[2] || s1->ne[3] % s0->ne[3]) {
                return false;
            }
            const size_t es = ggml_type_size(s0->type);
            for (int d = 0; d < 4; ++d) {
                if (s0->nb[d] % es) {
                    return false;
                }
            }
            I.op    = VM_MUL_MAT;
            I.ip[0] = s0->type == GGML_TYPE_BF16;
            // long K and few outputs: a work-group per output keeps the whole GPU busy; short K: a work-item per output
            I.ip[1] = s0->ne[0] >= 1024 && ggml_nelements(n) < 4 * VM_NWG * (VM_WGS / VM_SG) ? 1 : s0->ne[0] <= 32 ? 2 : 0;
            set(1, s0);
            set(2, s1);
            break;
        }
        default:
            return false;
    }
    set(0, n);
    if (!fits) {
        return false;
    }
    // fast paths (ip5): bit 0 dst contiguous, bit 1 src0 contiguous with dst's shape, bits 2-3 src1: 1 contiguous
    // with dst's shape, 2 a contiguous row of ne0 broadcast over the rest, 3 a single value
    if (I.op == VM_BIN || I.op == VM_UNARY || I.op == VM_FILL || I.op == VM_COPY) {
        int fl = 0;
        if (ggml_is_contiguous(n) && n->type == GGML_TYPE_F32) {
            fl |= 1;
            if (s0 && I.op != VM_FILL && ggml_is_contiguous(s0) && (same_shape(n, s0) || I.op == VM_COPY)) {
                fl |= 2;
            }
            if (I.op == VM_BIN) {
                if (ggml_is_contiguous(s1) && same_shape(n, s1)) {
                    fl |= 1 << 2;
                } else if (ggml_is_contiguous(s1) && s1->ne[0] == n->ne[0] && ggml_nrows(s1) == 1) {
                    fl |= 2 << 2;
                } else if (ggml_nelements(s1) == 1) {
                    fl |= 3 << 2;
                }
            }
        }
        I.ip[5] = fl;
    }
    if (ins) {
        *ins = I;
    }
    return true;
}

// ---- device side --------------------------------------------------------------------------------------------

inline int off4(const vm_tensor & t, int i0, int i1, int i2, int i3) {
    return i0 * t.nb[0] + i1 * t.nb[1] + i2 * t.nb[2] + i3 * t.nb[3];
}

inline float ldf(const vm_tensor & t, int i0, int i1, int i2, int i3) {
    return *(const float *) (t.data + off4(t, i0, i1, i2, i3));
}

inline void unravel(int e, const int32_t * ne, int & i0, int & i1, int & i2, int & i3) {
    i0 = e % ne[0];
    e /= ne[0];
    i1 = e % ne[1];
    e /= ne[1];
    i2 = e % ne[2];
    i3 = e / ne[2];
}

inline void grid_sync(const sycl::nd_item<1> & it, uint32_t * bar) {
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
    sycl::group_barrier(it.get_group());
    if (it.get_local_id(0) == 0) {
        sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device> cnt(bar[0]);
        sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device> gen(bar[16]);
        const uint32_t my = gen.load(sycl::memory_order::acquire);
        if (cnt.fetch_add(1u) == (uint32_t) VM_NWG - 1) {
            cnt.store(0u, sycl::memory_order::relaxed);
            gen.fetch_add(1u, sycl::memory_order::release);
        } else {
            // poll with a back-off: tight polling of one L3 line by many work-groups slows everyone's memory traffic
            uint32_t spin = 0;
            while (gen.load(sycl::memory_order::relaxed) == my) {
                float z = (float) spin;
                for (int w = 0; w < VM_BACKOFF; ++w) {
                    z = sycl::fma(z, 0.999f, 1.0f);
                }
                spin += z < 0.0f;  // keeps the delay loop
            }
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
        }
    }
    sycl::group_barrier(it.get_group());
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
}

// work-group reduction: sub-groups, then the first sub-group over their partials in SLM (sl: >= VM_WGS / VM_SG)
inline float wg_reduce(const sycl::nd_item<1> & it, float * sl, float v, bool mx) {
    const auto sg   = it.get_sub_group();
    const int  sgid = (int) sg.get_group_linear_id();
    const int  lane = (int) sg.get_local_linear_id();
    v = mx ? sycl::reduce_over_group(sg, v, sycl::maximum<float>()) : sycl::reduce_over_group(sg, v, sycl::plus<float>());
    sycl::group_barrier(it.get_group());
    if (lane == 0) {
        sl[sgid] = v;
    }
    sycl::group_barrier(it.get_group());
    float w = lane < VM_WGS / VM_SG ? sl[lane] : (mx ? -INFINITY : 0.0f);
#pragma unroll
    for (int u = VM_SG; u < VM_WGS / VM_SG; u += VM_SG) {
        const float z = sl[lane + u];
        w             = mx ? sycl::fmax(w, z) : w + z;
    }
    return mx ? sycl::reduce_over_group(sg, w, sycl::maximum<float>()) : sycl::reduce_over_group(sg, w, sycl::plus<float>());
}

constexpr int VM_CHUNK = 40;  // instructions staged in SLM at a time

struct vm_kernel {
    const vm_ins * ins;
    int            n;
    uint32_t *     bar;
    uint64_t *     prof;  // GGML_SYCL_VM_PROF: clock at each instruction start (work-group 0), n + 1 entries
    sycl::local_accessor<float, 1>  slm;
    sycl::local_accessor<vm_ins, 1> sins;

    // one instruction over threads [tid, nt) of the participating work-groups [wgi, nwg)
    static void exec(const vm_ins & I, const sycl::nd_item<1> & it, int tid, int nt, int wgi, int nwg, float * sl) {
        const int  lid  = (int) it.get_local_id(0);
        const auto sg   = it.get_sub_group();
        const int  lane = (int) sg.get_local_linear_id();
        const int  sgi  = tid / VM_SG;
        const int  nsg  = nt / VM_SG;
        const vm_tensor & d  = I.t[0];
        const vm_tensor & a  = I.t[1];
        const vm_tensor & b  = I.t[2];
        const int         ne = d.ne[0] * d.ne[1] * d.ne[2] * d.ne[3];
        switch (I.op) {
            case VM_BIN: {
                const int o  = I.ip[0];
                const int fl = I.ip[5];
                if ((fl & 3) == 3 && (fl >> 2) != 0) {
                    const float * x  = (const float *) a.data;
                    const float * y  = (const float *) b.data;
                    float *       z  = (float *) d.data;
                    const int     bm = fl >> 2, n0 = d.ne[0];
                    for (int e = tid; e < ne; e += nt) {
                        const float u = x[e];
                        const float v = bm == 1 ? y[e] : bm == 2 ? y[e % n0] : y[0];
                        z[e]          = o == 0 ? u + v : o == 1 ? u - v : o == 2 ? u * v : u / v;
                    }
                    break;
                }
                for (int e = tid; e < ne; e += nt) {
                    int i0, i1, i2, i3;
                    unravel(e, d.ne, i0, i1, i2, i3);
                    const float x = ldf(a, i0, i1, i2, i3);
                    const float y = ldf(b, i0 % b.ne[0], i1 % b.ne[1], i2 % b.ne[2], i3 % b.ne[3]);
                    *(float *) (d.data + off4(d, i0, i1, i2, i3)) = o == 0 ? x + y : o == 1 ? x - y : o == 2 ? x * y : x / y;
                }
                break;
            }
            case VM_UNARY: {
                const int   o  = I.ip[0];
                const float f0 = I.fp[0], f1 = I.fp[1];
                if ((I.ip[5] & 3) == 3) {
                    const float * x = (const float *) a.data;
                    float *       z = (float *) d.data;
                    for (int e = tid; e < ne; e += nt) {
                        const float v = x[e];
                        z[e] = o == 0 ? sycl::tanh(v) : o == 1 ? 1.0f / (1.0f + sycl::exp(-v)) : o == 2 ? sycl::log(v) :
                               o == 3 ? sycl::fmin(sycl::fmax(v, f0), f1) : v * f0 + f1;
                    }
                    break;
                }
                for (int e = tid; e < ne; e += nt) {
                    int i0, i1, i2, i3;
                    unravel(e, d.ne, i0, i1, i2, i3);
                    const float x = ldf(a, i0, i1, i2, i3);
                    float       r;
                    switch (o) {
                        case 0: r = sycl::tanh(x); break;
                        case 1: r = 1.0f / (1.0f + sycl::exp(-x)); break;
                        case 2: r = sycl::log(x); break;
                        case 3: r = sycl::fmin(sycl::fmax(x, f0), f1); break;
                        default: r = x * f0 + f1; break;
                    }
                    *(float *) (d.data + off4(d, i0, i1, i2, i3)) = r;
                }
                break;
            }
            case VM_FILL:
                if (I.ip[5] & 1) {
                    for (int e = tid; e < ne; e += nt) {
                        ((float *) d.data)[e] = I.fp[0];
                    }
                    break;
                }
                for (int e = tid; e < ne; e += nt) {
                    int i0, i1, i2, i3;
                    unravel(e, d.ne, i0, i1, i2, i3);
                    *(float *) (d.data + off4(d, i0, i1, i2, i3)) = I.fp[0];
                }
                break;
            case VM_COPY: {
                const int isi = I.ip[0];
                if ((I.ip[5] & 3) == 3) {
                    for (int e = tid; e < ne; e += nt) {
                        ((float *) d.data)[e] = isi ? (float) ((const int32_t *) a.data)[e] : ((const float *) a.data)[e];
                    }
                    break;
                }
                if (I.ip[5] & 1) {
                    for (int e = tid; e < ne; e += nt) {
                        int j0, j1, j2, j3;
                        unravel(e, a.ne, j0, j1, j2, j3);
                        const char * p = a.data + off4(a, j0, j1, j2, j3);
                        ((float *) d.data)[e] = isi ? (float) *(const int32_t *) p : *(const float *) p;
                    }
                    break;
                }
                for (int e = tid; e < ne; e += nt) {
                    int i0, i1, i2, i3, j0, j1, j2, j3;
                    unravel(e, d.ne, i0, i1, i2, i3);
                    unravel(e, a.ne, j0, j1, j2, j3);
                    const char * p = a.data + off4(a, j0, j1, j2, j3);
                    *(float *) (d.data + off4(d, i0, i1, i2, i3)) = isi ? (float) *(const int32_t *) p : *(const float *) p;
                }
                break;
            }
            case VM_CONCAT: {
                const int dim = I.ip[0];
                for (int e = tid; e < ne; e += nt) {
                    int i[4];
                    unravel(e, d.ne, i[0], i[1], i[2], i[3]);
                    float v;
                    if (i[dim] < a.ne[dim]) {
                        v = ldf(a, i[0], i[1], i[2], i[3]);
                    } else {
                        int j[4] = { i[0], i[1], i[2], i[3] };
                        j[dim] -= a.ne[dim];
                        v = ldf(b, j[0], j[1], j[2], j[3]);
                    }
                    *(float *) (d.data + off4(d, i[0], i[1], i[2], i[3])) = v;
                }
                break;
            }
            case VM_REPEAT:
                for (int e = tid; e < ne; e += nt) {
                    int i0, i1, i2, i3;
                    unravel(e, d.ne, i0, i1, i2, i3);
                    *(float *) (d.data + off4(d, i0, i1, i2, i3)) = ldf(a, i0 % a.ne[0], i1 % a.ne[1], i2 % a.ne[2], i3 % a.ne[3]);
                }
                break;
            case VM_PAD:
                for (int e = tid; e < ne; e += nt) {
                    int i0, i1, i2, i3;
                    unravel(e, d.ne, i0, i1, i2, i3);
                    const int  j0 = i0 - I.ip[0], j1 = i1 - I.ip[1], j2 = i2 - I.ip[2], j3 = i3 - I.ip[3];
                    const bool in = j0 >= 0 && j0 < a.ne[0] && j1 >= 0 && j1 < a.ne[1] && j2 >= 0 && j2 < a.ne[2] && j3 >= 0 &&
                                    j3 < a.ne[3];
                    *(float *) (d.data + off4(d, i0, i1, i2, i3)) = in ? ldf(a, j0, j1, j2, j3) : 0.0f;
                }
                break;
            case VM_GET_ROWS:
                for (int e = tid; e < ne; e += nt) {
                    int i0, i1, i2, i3;
                    unravel(e, d.ne, i0, i1, i2, i3);
                    const int r = *(const int32_t *) (b.data + off4(b, i1, i2, i3, 0));
                    *(float *) (d.data + off4(d, i0, i1, i2, i3)) = ldf(a, i0, r, i2, i3);
                }
                break;
            case VM_SSM_CONV:
                for (int e = tid; e < ne; e += nt) {
                    int c, t, s, u;
                    unravel(e, d.ne, c, t, s, u);
                    float acc = 0.0f;
                    for (int q = 0; q < b.ne[0]; ++q) {
                        acc += ldf(a, t + q, c, s, 0) * ldf(b, q, c, 0, 0);
                    }
                    *(float *) (d.data + off4(d, c, t, s, u)) = acc;
                }
                break;
            case VM_SET_ROWS: {
                // a sub-group per destination block (q8_0: 32 values, 2 per lane); f16 / f32: a work-item per value
                const int rows = a.ne[1] * a.ne[2] * a.ne[3];
                if (I.ip[0] == 0) {
                    const int per = a.ne[0] / QK8_0;
                    for (int e = sgi; e < per * rows; e += nsg) {
                        const int blk = e % per;
                        int       r   = e / per;
                        const int i01 = r % a.ne[1];
                        r /= a.ne[1];
                        const int     i02 = r % a.ne[2];
                        const int     i03 = r / a.ne[2];
                        const int64_t dr  = *(const int64_t *) (b.data + off4(b, i01, i02 % b.ne[1], i03 % b.ne[2], 0));
                        char * dp = d.data + dr * (int64_t) d.nb[1] + (int64_t) i02 * d.nb[2] + (int64_t) i03 * d.nb[3] +
                                    (int64_t) blk * sizeof(block_q8_0);
                        const float v0 = ldf(a, blk * QK8_0 + lane, i01, i02, i03);
                        const float v1 = ldf(a, blk * QK8_0 + 16 + lane, i01, i02, i03);
                        const float am = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
                        const float dd = am / 127.0f;
                        const float id = dd != 0.0f ? 1.0f / dd : 0.0f;
                        if (lane == 0) {
                            *(sycl::half *) dp = (sycl::half) dd;
                        }
                        ((int8_t *) (dp + 2))[lane]      = (int8_t) sycl::round(v0 * id);
                        ((int8_t *) (dp + 2))[16 + lane] = (int8_t) sycl::round(v1 * id);
                    }
                } else {
                    const int per = a.ne[0];
                    for (int e = tid; e < per * rows; e += nt) {
                        const int c = e % per;
                        int       r = e / per;
                        const int i01 = r % a.ne[1];
                        r /= a.ne[1];
                        const int     i02 = r % a.ne[2];
                        const int     i03 = r / a.ne[2];
                        const int64_t dr  = *(const int64_t *) (b.data + off4(b, i01, i02 % b.ne[1], i03 % b.ne[2], 0));
                        char * dp = d.data + dr * (int64_t) d.nb[1] + (int64_t) i02 * d.nb[2] + (int64_t) i03 * d.nb[3];
                        const float v = ldf(a, c, i01, i02, i03);
                        if (I.ip[0] == 1) {
                            ((sycl::half *) dp)[c] = (sycl::half) v;
                        } else {
                            ((float *) dp)[c] = v;
                        }
                    }
                }
                break;
            }
            case VM_RMS_NORM:
            case VM_L2_NORM:
            case VM_SOFT_MAX:
            case VM_SUM_ROWS: {
                const int   rows = a.ne[1] * a.ne[2] * a.ne[3];
                const int   n0   = a.ne[0];
                const float f0   = I.fp[0];
                const int   op   = I.op;
                if (I.ip[1]) {
                    // a sub-group per row (short rows): up to 8 values per lane in registers
                    for (int r = sgi; r < rows; r += nsg) {
                        const int i1 = r % a.ne[1], i2 = (r / a.ne[1]) % a.ne[2], i3 = r / (a.ne[1] * a.ne[2]);
                        float     x[8];
                        float     acc = op == VM_SOFT_MAX ? -INFINITY : 0.0f;
#pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            const int j = lane + u * VM_SG;
                            x[u]        = j < n0 ? ldf(a, j, i1, i2, i3) : 0.0f;
                            if (j < n0) {
                                acc = op == VM_SOFT_MAX ? sycl::fmax(acc, x[u] * f0) : op == VM_SUM_ROWS ? acc + x[u] : acc + x[u] * x[u];
                            }
                        }
                        if (op == VM_SOFT_MAX) {
                            const float m = sycl::reduce_over_group(sg, acc, sycl::maximum<float>());
                            float       s = 0.0f;
#pragma unroll
                            for (int u = 0; u < 8; ++u) {
                                const int j = lane + u * VM_SG;
                                x[u]        = j < n0 ? sycl::exp(x[u] * f0 - m) : 0.0f;
                                s += x[u];
                            }
                            const float is = 1.0f / sycl::reduce_over_group(sg, s, sycl::plus<float>());
#pragma unroll
                            for (int u = 0; u < 8; ++u) {
                                const int j = lane + u * VM_SG;
                                if (j < n0) {
                                    *(float *) (d.data + off4(d, j, i1, i2, i3)) = x[u] * is;
                                }
                            }
                        } else {
                            const float s = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                            if (op == VM_SUM_ROWS) {
                                if (lane == 0) {
                                    *(float *) (d.data + off4(d, 0, i1, i2, i3)) = s;
                                }
                            } else {
                                const float sc = op == VM_RMS_NORM ? 1.0f / sycl::sqrt(s / n0 + f0) : 1.0f / sycl::fmax(sycl::sqrt(s), f0);
#pragma unroll
                                for (int u = 0; u < 8; ++u) {
                                    const int j = lane + u * VM_SG;
                                    if (j < n0) {
                                        *(float *) (d.data + off4(d, j, i1, i2, i3)) = x[u] * sc;
                                    }
                                }
                            }
                        }
                    }
                    break;
                }
                // a work-group per row: the values stay in registers (n0 <= 4 * VM_WGS)
                for (int r = wgi; r < rows; r += nwg) {
                    const int i1 = r % a.ne[1], i2 = (r / a.ne[1]) % a.ne[2], i3 = r / (a.ne[1] * a.ne[2]);
                    float     x[4];
                    float     acc = op == VM_SOFT_MAX ? -INFINITY : 0.0f;
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const int j = lid + u * VM_WGS;
                        x[u]        = j < n0 ? ldf(a, j, i1, i2, i3) : 0.0f;
                        if (j < n0) {
                            acc = op == VM_SOFT_MAX ? sycl::fmax(acc, x[u] * f0) : op == VM_SUM_ROWS ? acc + x[u] : acc + x[u] * x[u];
                        }
                    }
                    if (op == VM_SOFT_MAX) {
                        const float m = wg_reduce(it, sl, acc, true);
                        float       s = 0.0f;
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const int j = lid + u * VM_WGS;
                            x[u]        = j < n0 ? sycl::exp(x[u] * f0 - m) : 0.0f;
                            s += x[u];
                        }
                        const float is = 1.0f / wg_reduce(it, sl, s, false);
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const int j = lid + u * VM_WGS;
                            if (j < n0) {
                                *(float *) (d.data + off4(d, j, i1, i2, i3)) = x[u] * is;
                            }
                        }
                    } else {
                        const float s = wg_reduce(it, sl, acc, false);
                        if (op == VM_SUM_ROWS) {
                            if (lid == 0) {
                                *(float *) (d.data + off4(d, 0, i1, i2, i3)) = s;
                            }
                        } else {
                            const float sc = op == VM_RMS_NORM ? 1.0f / sycl::sqrt(s / n0 + f0) : 1.0f / sycl::fmax(sycl::sqrt(s), f0);
#pragma unroll
                            for (int u = 0; u < 4; ++u) {
                                const int j = lid + u * VM_WGS;
                                if (j < n0) {
                                    *(float *) (d.data + off4(d, j, i1, i2, i3)) = x[u] * sc;
                                }
                            }
                        }
                    }
                }
                break;
            }
            case VM_ARGSORT: {
                // a sub-group per row (n0 <= 128): lane holds 8 values; rank = values ordered before it
                const int rows = a.ne[1] * a.ne[2] * a.ne[3];
                const int n0   = a.ne[0];
                const int asc  = I.ip[0] == 0;
                for (int r = sgi; r < rows; r += nsg) {
                    const int i1 = r % a.ne[1], i2 = (r / a.ne[1]) % a.ne[2], i3 = r / (a.ne[1] * a.ne[2]);
                    float     v[8];
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int j = lane + u * VM_SG;
                        v[u]        = j < n0 ? ldf(a, j, i1, i2, i3) : (asc ? INFINITY : -INFINITY);
                    }
                    int rank[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll 1
                    for (int u2 = 0; u2 < 8; ++u2) {
#pragma unroll 1
                        for (int l2 = 0; l2 < VM_SG; ++l2) {
                            const float w  = sycl::select_from_group(sg, v[u2], l2);
                            const int   jw = l2 + u2 * VM_SG;
#pragma unroll
                            for (int u = 0; u < 8; ++u) {
                                const int j = lane + u * VM_SG;
                                rank[u] += asc ? (w < v[u] || (w == v[u] && jw < j)) : (w > v[u] || (w == v[u] && jw < j));
                            }
                        }
                    }
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int j = lane + u * VM_SG;
                        if (j < n0) {
                            *(int32_t *) (d.data + off4(d, rank[u], i1, i2, i3)) = j;
                        }
                    }
                }
                break;
            }
            case VM_MUL_MAT: {
                // dst[i, j, i2, i3] = sum_k a[k, i, i2 / r2, i3 / r3] * b[k, j, i2, i3]
                const int  K    = a.ne[0];
                const int  r2   = d.ne[2] / a.ne[2], r3 = d.ne[3] / a.ne[3];
                const bool bf   = I.ip[0];
                const int  mode = I.ip[1];
                auto       lda  = [&](const char * ap, int q) {
                    return bf ? (float) *(const sycl::ext::oneapi::bfloat16 *) (ap + q * a.nb[0]) :
                                *(const float *) (ap + q * a.nb[0]);
                };
                if (mode == 1) {  // a work-group per output (long K)
                    for (int e = wgi; e < ne; e += nwg) {
                        int i, j, i2, i3;
                        unravel(e, d.ne, i, j, i2, i3);
                        const char * ap = a.data + off4(a, 0, i, i2 / r2, i3 / r3);
                        float        s  = 0.0f;
                        for (int q = lid; q < K; q += VM_WGS) {
                            s += lda(ap, q) * ldf(b, q, j, i2, i3);
                        }
                        s = wg_reduce(it, sl, s, false);
                        if (lid == 0) {
                            *(float *) (d.data + off4(d, i, j, i2, i3)) = s;
                        }
                    }
                } else if (mode == 2) {  // a work-item per output (short K)
                    for (int e = tid; e < ne; e += nt) {
                        int i, j, i2, i3;
                        unravel(e, d.ne, i, j, i2, i3);
                        const char * ap = a.data + off4(a, 0, i, i2 / r2, i3 / r3);
                        const char * bp = b.data + off4(b, 0, j, i2, i3);
                        float        s0 = 0.0f, s1 = 0.0f;
                        int          q  = 0;
                        for (; q + 2 <= K; q += 2) {
                            s0 += lda(ap, q) * *(const float *) (bp + q * b.nb[0]);
                            s1 += lda(ap, q + 1) * *(const float *) (bp + (q + 1) * b.nb[0]);
                        }
                        if (q < K) {
                            s0 += lda(ap, q) * *(const float *) (bp + q * b.nb[0]);
                        }
                        *(float *) (d.data + off4(d, i, j, i2, i3)) = s0 + s1;
                    }
                } else {  // a sub-group per output
                    for (int e = sgi; e < ne; e += nsg) {
                        int i, j, i2, i3;
                        unravel(e, d.ne, i, j, i2, i3);
                        const char * ap = a.data + off4(a, 0, i, i2 / r2, i3 / r3);
                        const char * bp = b.data + off4(b, 0, j, i2, i3);
                        float        s  = 0.0f;
                        for (int q = lane; q < K; q += VM_SG) {
                            s += lda(ap, q) * *(const float *) (bp + q * b.nb[0]);
                        }
                        s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
                        if (lane == 0) {
                            *(float *) (d.data + off4(d, i, j, i2, i3)) = s;
                        }
                    }
                }
                break;
            }
            default:
                break;
        }
    }

    [[sycl::reqd_sub_group_size(VM_SG)]] void operator()(sycl::nd_item<1> it) const {
        const int gid = (int) it.get_global_id(0);
        const int wg  = (int) it.get_group(0);
        const int lid = (int) it.get_local_id(0);
        float *   sl  = slm.get_multi_ptr<sycl::access::decorated::no>().get();
        vm_ins *  si  = sins.get_multi_ptr<sycl::access::decorated::no>().get();

        for (int c0 = 0; c0 < n; c0 += VM_CHUNK) {
            const int cnt = n - c0 < VM_CHUNK ? n - c0 : VM_CHUNK;
            // stage the chunk's instructions in SLM
            sycl::group_barrier(it.get_group());
            {
                const uint32_t * src = (const uint32_t *) (ins + c0);
                uint32_t *       dst = (uint32_t *) si;
                const int        nd  = cnt * (int) (sizeof(vm_ins) / 4);
                for (int w = lid; w < nd; w += VM_WGS) {
                    dst[w] = src[w];
                }
            }
            sycl::group_barrier(it.get_group());
            for (int k = 0; k < cnt; ++k) {
                const vm_ins & I = si[k];
                if (I.barrier == 2) {
                    grid_sync(it, bar);
                } else if (I.barrier == 1 && wg == 0) {
                    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::work_group);
                    sycl::group_barrier(it.get_group());
                }
                if (prof && wg == 0 && lid == 0) {
                    prof[c0 + k] = sycl::ext::oneapi::experimental::clock<sycl::ext::oneapi::experimental::clock_scope::sub_group>();
                }
                const bool nar = I.narrow;
                if (!nar || wg == 0) {
                    exec(I, it, nar ? lid : gid, nar ? VM_WGS : VM_NWG * VM_WGS, nar ? 0 : wg, nar ? 1 : VM_NWG, sl);
                }
            }
        }
        if (prof) {
            grid_sync(it, bar);
            if (wg == 0 && lid == 0) {
                prof[n] = sycl::ext::oneapi::experimental::clock<sycl::ext::oneapi::experimental::clock_scope::sub_group>();
            }
        }
    }
};

// byte range of a tensor as it is addressed
// al: the access is element-aligned (a contiguous f32 run where element e is touched only by the work-item that
// owns linear index e, nar telling which partition); two aligned accesses of the same run never need a barrier
struct range {
    const char * lo, * hi;
    bool         al  = false;
    bool         nar = false;
};

range range_of(const ggml_tensor * t, bool al = false, bool nar = false) {
    return { (const char *) t->data, (const char *) t->data + ggml_nbytes(t), al, nar };
}

bool overlaps(const range & a, const std::vector<range> & v) {
    for (const range & b : v) {
        if (a.lo < b.hi && b.lo < a.hi) {
            if (a.al && b.al && a.nar == b.nar && a.lo == b.lo && a.hi == b.hi) {
                continue;
            }
            return true;
        }
    }
    return false;
}

}  // namespace

// GGML_SYCL_VM_SELFTEST=1: time synthetic instruction lists (2000 dependent ADDs of 2304 floats) once
static void vm_selftest(dpct::queue_ptr q) {
    const int N = 2000, E = 2304;
    float *   v = sycl::malloc_device<float>(3 * E, *q);
    q->fill(v, 1.0f, 3 * E).wait();
    uint32_t * bar = sycl::malloc_device<uint32_t>(32, *q);
    q->memset(bar, 0, 32 * sizeof(uint32_t)).wait();
    vm_ins *   dins = sycl::malloc_device<vm_ins>(N, *q);
    auto mk = [&](int i, bool narrow, int barrier, bool fast) {
        vm_ins I{};
        I.op = VM_BIN; I.ip[0] = 0; I.narrow = narrow; I.barrier = i ? barrier : 0;
        I.ip[5] = fast ? (3 | (1 << 2)) : 0;
        for (int k = 0; k < 3; ++k) {
            I.t[k].data = (char *) (v + E * ((k == 0 ? i + 1 : i) % 2));
            I.t[k].ne[0] = E; I.t[k].ne[1] = I.t[k].ne[2] = I.t[k].ne[3] = 1;
            I.t[k].nb[0] = 4; I.t[k].nb[1] = I.t[k].nb[2] = I.t[k].nb[3] = 4 * E;
        }
        I.t[2].data = (char *) (v + 2 * E);
        return I;
    };
    struct cfg { const char * name; bool narrow; int barrier; bool fast; };
    const cfg cs[] = { { "narrow+local fast", true, 1, true }, { "narrow+local generic", true, 1, false },
                       { "wide+grid fast", false, 2, true }, { "wide+grid generic", false, 2, false },
                       { "narrow no-barrier fast", true, 0, true }, { "wide no-barrier fast", false, 0, true } };
    for (const cfg & c : cs) {
        std::vector<vm_ins> h(N);
        for (int i = 0; i < N; ++i) h[i] = mk(i, c.narrow, c.barrier, c.fast);
        q->memcpy(dins, h.data(), N * sizeof(vm_ins)).wait();
        double best = 1e9;
        for (int r = 0; r < 6; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            q->submit([&](sycl::handler & cgh) {
                sycl::local_accessor<float, 1>  slm(sycl::range<1>(VM_WGS), cgh);
                sycl::local_accessor<vm_ins, 1> sins(sycl::range<1>(VM_CHUNK), cgh);
                cgh.parallel_for(sycl::nd_range<1>(VM_NWG * VM_WGS, VM_WGS), vm_kernel{ dins, N, bar, nullptr, slm, sins });
            }).wait();
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            if (r) best = std::min(best, us);
        }
        fprintf(stderr, "ink-vm selftest: %-24s %.2f us/op\n", c.name, best / N);
    }
    sycl::free(v, *q); sycl::free(bar, *q); sycl::free(dins, *q);
}

void ggml_sycl_vm_prepare(ggml_backend_sycl_context & ctx, const ggml_cgraph * g) {
    vm_state & S = g_vm;
    {
        static bool done = false;
        if (!done && getenv("GGML_SYCL_VM_SELFTEST")) {
            done = true;
            vm_selftest(ctx.stream());
        }
    }
    static const bool prof_on = getenv("GGML_SYCL_VM_PROF") != nullptr;
    if (prof_on && S.active && S.prof && !S.prof_lab.empty()) {
        ctx.stream()->wait();
        std::vector<uint64_t> t(S.host.size() + S.stretches.size());
        S.upq->memcpy(t.data(), S.prof, t.size() * sizeof(uint64_t)).wait();
        bool ok = true;
        // layout: stretch s uses entries [ins0 + s, ins0 + s + n_ins]
        for (size_t si = 0; si < S.stretches.size() && ok; ++si) {
            const vm_stretch & st = S.stretches[si];
            const size_t base = st.ins0 + si;
            for (int k = 0; k < st.n_ins; ++k) {
                const uint64_t a = t[base + k], b = t[base + k + 1];
                if (b < a || b - a > 100000000ull) { ok = false; break; }
                auto & acc = S.prof_acc[S.prof_lab[st.ins0 + k]];
                acc.first += (double) (b - a);
                acc.second++;
            }
        }
        if (ok && ++S.prof_graphs % 32 == 0) {
            std::vector<std::pair<double, std::string>> v;
            double tot = 0;
            for (auto & kv : S.prof_acc) { v.push_back({ kv.second.first, kv.first }); tot += kv.second.first; }
            std::sort(v.rbegin(), v.rend());
            fprintf(stderr, "ink-vm prof: %ld graphs, %.1f Mticks per graph in stretches\n", S.prof_graphs, tot / S.prof_graphs / 1e6);
            for (size_t q = 0; q < v.size() && q < 24; ++q) {
                const auto & a = S.prof_acc[v[q].second];
                fprintf(stderr, "ink-vm prof:   %-40s %6.1f%% %7.1f per graph %8.0f ticks each\n", v[q].second.c_str(),
                        100.0 * v[q].first / tot, (double) a.second / S.prof_graphs, v[q].first / a.second);
            }
        }
    }
    S.active     = false;
    S.stretches.clear();
    S.host.clear();
    S.prof_lab.clear();
    if (!vm_enabled() || !decode_graph(g)) {
        return;
    }
    S.node_stretch.assign(g->n_nodes, -1);

    // hazards since the last grid barrier, split by who ran the op (all work-groups / work-group 0), and since the
    // last work-group barrier of work-group 0
    std::vector<range> wr_w, ww_w, wr_n, ww_n, lr_n, lw_n;
    static const int64_t narrow_max = getenv("GGML_SYCL_VM_NARROW") ? atoll(getenv("GGML_SYCL_VM_NARROW")) : 0;
    auto hz = [](const std::vector<range> & r_now, const range & w_now, const std::vector<range> & rr, const std::vector<range> & ww) {
        if (overlaps(w_now, rr) || overlaps(w_now, ww)) {
            return true;
        }
        for (const range & r : r_now) {
            if (overlaps(r, ww)) {
                return true;
            }
        }
        return false;
    };
    int cur = -1;  // open stretch
    for (int i = 0; i < g->n_nodes; ++i) {
        const ggml_tensor * n = g->nodes[i];
        if (is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        vm_ins ins;
        if (!vm_encode(n, &ins)) {
            cur = -1;
            continue;
        }
        if (cur < 0) {
            S.stretches.push_back({ i, i, (int) S.host.size(), 0 });
            cur = (int) S.stretches.size() - 1;
            wr_w.clear(); ww_w.clear(); wr_n.clear(); ww_n.clear(); lr_n.clear(); lw_n.clear();
        }
        // work estimate: elements, times K for a mat-mul
        int64_t work = std::max(ggml_nelements(n), n->src[0] ? ggml_nelements(n->src[0]) : 0);
        if (n->op == GGML_OP_MUL_MAT) {
            work = ggml_nelements(n) * n->src[0]->ne[0];
        }
        ins.narrow = work <= narrow_max;
        const bool fast = (ins.op == VM_BIN || ins.op == VM_UNARY || ins.op == VM_COPY || ins.op == VM_FILL) &&
                          (ins.ip[5] & 1) && (ins.op == VM_FILL || (ins.ip[5] & 2));
        static const bool align_on = !getenv("GGML_SYCL_VM_NOALIGN");
        std::vector<range> r_now;
        for (int s = 0; s < GGML_MAX_SRC && n->src[s]; ++s) {
            const bool al = align_on && fast && (s == 0 || (s == 1 && ins.op == VM_BIN && (ins.ip[5] >> 2) == 1)) &&
                            ins.op != VM_COPY;
            r_now.push_back(range_of(n->src[s], al, ins.narrow));
        }
        const range w_now = range_of(n, align_on && fast, ins.narrow);
        const bool  h_w   = hz(r_now, w_now, wr_w, ww_w);
        const bool  h_n   = hz(r_now, w_now, wr_n, ww_n);
        if (h_w || (!ins.narrow && h_n)) {
            ins.barrier = 2;
            wr_w.clear(); ww_w.clear(); wr_n.clear(); ww_n.clear(); lr_n.clear(); lw_n.clear();
        } else if (ins.narrow && hz(r_now, w_now, lr_n, lw_n)) {
            ins.barrier = 1;
            lr_n.clear(); lw_n.clear();
        }
        if (ins.narrow) {
            wr_n.insert(wr_n.end(), r_now.begin(), r_now.end()); ww_n.push_back(w_now);
            lr_n.insert(lr_n.end(), r_now.begin(), r_now.end()); lw_n.push_back(w_now);
        } else {
            wr_w.insert(wr_w.end(), r_now.begin(), r_now.end()); ww_w.push_back(w_now);
        }
        if (prof_on) {
            std::string lab = std::string(ggml_op_desc(n)) + (ins.barrier == 2 ? " +gbar" : ins.barrier == 1 ? " +lbar" : "") +
                              (ins.narrow ? " n" : " W");
            if (n->op == GGML_OP_MUL_MAT) {
                lab += " " + std::to_string(n->src[0]->ne[0]) + "x" + std::to_string(n->src[0]->ne[1]) + (ins.ip[1] == 1 ? " wg" : ins.ip[1] == 2 ? " wi" : "");
            }
            S.prof_lab.push_back(lab);
        }
        S.host.push_back(ins);
        vm_stretch & st = S.stretches[cur];
        st.last         = i;
        st.n_ins++;
        S.node_stretch[i] = cur;
    }
    if (S.host.empty()) {
        return;
    }

    // upload outside the main stream (it may be recording a SYCL graph)
    dpct::queue_ptr q = ctx.stream();
    if (!S.upq) {
        S.upq = new sycl::queue(q->get_context(), q->get_device(), sycl::property::queue::in_order{});
        S.bar = sycl::malloc_device<uint32_t>(32, *S.upq);
        S.upq->memset(S.bar, 0, 32 * sizeof(uint32_t)).wait();
    }
    S.cur = (S.cur + 1) % vm_state::NBUF;
    const size_t need = S.host.size();
    if (S.cap[S.cur] < need) {
        if (S.buf[S.cur]) {
            q->wait_and_throw();
            sycl::free(S.buf[S.cur], *S.upq);
        }
        S.cap[S.cur] = need + need / 2;
        S.buf[S.cur] = sycl::malloc_device<vm_ins>(S.cap[S.cur], *S.upq);
    }
    S.upq->memcpy(S.buf[S.cur], S.host.data(), need * sizeof(vm_ins)).wait();
    if (prof_on && S.prof_cap < need + S.stretches.size()) {
        if (S.prof) {
            q->wait_and_throw();
            sycl::free(S.prof, *S.upq);
        }
        S.prof_cap = 2 * (need + S.stretches.size());
        S.prof     = sycl::malloc_device<uint64_t>(S.prof_cap, *S.upq);
    }
    S.planned = g;
    S.active  = true;

    static const bool dbg = getenv("GGML_SYCL_VM_DEBUG") != nullptr;
    if (dbg) {
        int ng = 0, nl = 0, nn = 0;
        for (const vm_ins & I : S.host) {
            ng += I.barrier == 2; nl += I.barrier == 1; nn += I.narrow;
        }
        fprintf(stderr, "ink-vm: %zu stretches, %zu instructions (%d narrow), %d grid + %d local barriers\n", S.stretches.size(),
                S.host.size(), nn, ng, nl);
    }
}

int ggml_sycl_vm_node(ggml_backend_sycl_context & ctx, const ggml_cgraph * g, int i) {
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
    const vm_ins * ins = S.buf[S.cur] + st.ins0;
    const int      n   = st.n_ins;
    uint32_t *     bar = S.bar;
    uint64_t *     prof = S.prof ? S.prof + st.ins0 + s : nullptr;
    ctx.stream()->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1>  slm(sycl::range<1>(VM_WGS), cgh);
        sycl::local_accessor<vm_ins, 1> sins(sycl::range<1>(VM_CHUNK), cgh);
        cgh.parallel_for(sycl::nd_range<1>(VM_NWG * VM_WGS, VM_WGS), vm_kernel{ ins, n, bar, prof, slm, sins });
    });
    return 1;
}
