// [a770] Inkling 2 decode "chain kernels": the small ops of a whole gap between heavy kernels (quantized mat-muls,
// MUL_MAT_ID, flash attention) run as one multi-work-group ESIMD kernel at the last node of the gap. On DG2 a tiny
// kernel costs 3-7 us even in a SYCL graph replay, and a decode graph of Inkling 2 Mini has ~3000 of them.
//
// 1. attention prep (per layer, ~25 kernels): the K and V paths (conv window and state store, norm, KV rotation, the
//    quantized row of the KV cache), the Q path (clip weight, norm, rotation) and the relative-position table
//    (norm, [rows, 24] product with the padded bias, minus the sinks). Every head / block of table rows is one
//    work-group, nothing is shared between work-groups.
//
// A chain is taken only if running all its nodes at its last node changes nothing: no other node inside the span
// overwrites what the chain reads after it was made, reads or overwrites what the chain writes, or reads one of the
// intermediates that are no longer computed.
//
// GGML_SYCL_CHAIN=mask (1 attention prep, 2 mix, 4 attention, 8 projections (off), 16 loop controls, 32 router (off);
// 256 no state copy, 512 expert sum in the mix),
// GGML_SYCL_CHAIN_DEBUG=1,
// GGML_SYCL_CHAIN_CHECK=1 (direct mode
// only, GGML_SYCL_ENABLE_GRAPH=0: every chain against the regular kernels of its nodes).

#include "ink-chain.hpp"
#include "dmmv.hpp"
#include "ink-fuse.hpp"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ink-chain-kernel.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ink_chain;

namespace {

int ch_mask() {
    static const int m = getenv("GGML_SYCL_CHAIN") ? (int) strtol(getenv("GGML_SYCL_CHAIN"), nullptr, 0) : 0xffd7;  // 8 (projections) and 32 (router: the fence + atomic of its last work-group alone cost 9 us) gain nothing
    return m;
}
int ch_debug() {
    static const int v = getenv("GGML_SYCL_CHAIN_DEBUG") ? atoi(getenv("GGML_SYCL_CHAIN_DEBUG")) : 0;
    return v;
}
bool ch_check() {
    static const bool on = getenv("GGML_SYCL_CHAIN_CHECK") && atoi(getenv("GGML_SYCL_CHAIN_CHECK"));
    return on;
}

struct ch_range {
    const char * lo = nullptr, * hi = nullptr;
};
ch_range rng(const ggml_tensor * t) {
    if (t->op == GGML_OP_SET_ROWS && t->type == GGML_TYPE_F32 && t->ne[0] == 3 && t->ne[1] > 1 && t->nb[2] == 12 && t->ne[3] == 1 &&
        t->nb[1] > (size_t) (12 * t->ne[2])) {
        // a conv state store into rollback slots [3, K, C]: a one-token chain writes slot 0, the plain state
        return { (const char *) t->data, (const char *) t->data + 12 * t->ne[2] };
    }
    return { (const char *) t->data, (const char *) t->data + ggml_nbytes(t) };
}
bool overlap(const ch_range & a, const ch_range & b) {
    return a.lo < b.hi && b.lo < a.hi;
}
const ggml_tensor * root(const ggml_tensor * t) {
    return t && t->view_src ? t->view_src : t;
}
bool is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_VIEW ||
           t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}
bool leaf(const ggml_tensor * t) {
    return t->op == GGML_OP_NONE && !t->view_src;
}
bool cont_f32(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) < (1 << 28);
}
float f_param(const ggml_tensor * t, int i) {
    float v;
    memcpy(&v, (const float *) t->op_params + i, sizeof(float));
    return v;
}

struct ch_plan {
    int              kind = 0;
    int              first = 0, last = 0;
    std::vector<int> nodes;  // the chain, in graph order
    std::vector<int> outs;   // nodes whose outputs the chain writes
    attn_prep_kernel attn;
    mix_par          mixp;
    fa_par           fap;
    std::vector<int> pre;    // nodes run by their regular kernels right before the chain's kernel
    std::vector<ggml_sycl_ink_control> ctl;       // controls
    int              ctl_E = 0, ctl_R = 0;
    ctl_par          ctlp;
    rt_par           rtp;
    std::vector<ggml_sycl_q8_0_gemv_job> jobs;  // projections
    int              job_cols = 0;
    bool             fa_q8 = false;
    int              nwg = 0;
    // for the check: what the chain reads from outside (tensor, reading node) and the other nodes of its span
    std::vector<std::pair<const ggml_tensor *, int>> ext;
    std::vector<int>                                 between;
};

struct ch_state {
    const ggml_cgraph *                       planned = nullptr;
    bool                                      active  = false;
    std::vector<int>                          role;  // per node: -1 none, -2 a chain node that is skipped, >= 0 the plan run there
    std::vector<int>                          owner; // per node: the plan it belongs to, or -1
    std::deque<ch_plan>                       plans;  // stable addresses: the pointers are filled in at the end
    sycl::queue *                             upq = nullptr;  // not the stream: that one may be recording a graph
    std::map<std::pair<const void *, int>, float *> derived;
    long                                      n_checked = 0, n_bad = 0;
    // outputs moved out of the graph allocator's buffer (see ch_planner::relocate): the scratch buffers, by order of
    // use in a graph (they stay: recorded SYCL graphs keep the pointers), and what to restore after the compute
    std::map<const void *, bool>                   hadamard_ok;  // by weight data
    std::vector<std::pair<char *, size_t>>         scratch;
    std::pair<char *, size_t>                      fa_part = { nullptr, 0 };  // the attention partials
    size_t                                         n_scratch = 0;
    std::vector<std::pair<ggml_tensor *, void *>>  undo;
    int                                            n_reloc = 0;
};
ch_state g_ch;

struct ch_planner {
    const ggml_cgraph *                           g;
    ch_state &                                    S;
    std::unordered_map<const ggml_tensor *, int>  index;
    std::map<std::string, int>                    why;
    // per tensor (view roots): the compute nodes that read it, in graph order, and the tensors that are views of it
    std::unordered_map<const ggml_tensor *, std::vector<int>>           users;
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> views;
    const std::vector<int> & users_of(const ggml_tensor * t) const {
        static const std::vector<int> none;
        auto                          it = users.find(t);
        return it == users.end() ? none : it->second;
    }

    bool nope(const char * w) {
        why[w]++;
        return false;
    }
    int idx(const ggml_tensor * t) const {
        auto it = index.find(t);
        return it == index.end() ? -1 : it->second;
    }
    // t is the compute node of this op in the graph
    bool node_is(const ggml_tensor * t, ggml_op op) const { return t && t->op == op && idx(t) >= 0; }

    // a derived copy of a weight on the device: kind 0 conv taps as [4][C]; kind 2: a [16, rows] table bias in blocks
    // of 16 rows, each [k][16], for `extra` rows (zeros past its own)
    const float * derive(const ggml_tensor * w, int kind, int64_t extra = 0) {
        const auto key = std::make_pair((const void *) w->data, kind);
        auto       it  = S.derived.find(key);
        if (it != S.derived.end()) {
            return it->second;
        }
        const size_t       n = ggml_nelements(w);
        std::vector<float> h(n), o;
        S.upq->memcpy(h.data(), w->data, n * sizeof(float)).wait();
        if (kind == 0) {
            const size_t C = w->ne[1];
            o.assign(n + 64, 0.0f);
            for (size_t c = 0; c < C; ++c) {
                for (size_t j = 0; j < 4; ++j) {
                    o[j * C + c] = h[4 * c + j];
                }
            }
        } else {
            const size_t rows = w->ne[1], nb = ((size_t) extra + 15) / 16;
            o.assign(nb * 256 + 64, 0.0f);
            for (size_t r = 0; r < rows && r < nb * 16; ++r) {
                for (size_t k = 0; k < 16; ++k) {
                    o[(r / 16) * 256 + k * 16 + r % 16] = h[r * 16 + k];
                }
            }
        }
        float * d = sycl::malloc_device<float>(o.size(), *S.upq);
        S.upq->memcpy(d, o.data(), o.size() * sizeof(float)).wait();
        S.derived[key] = d;
        return d;
    }

    // w is the orthonormal Walsh-Hadamard matrix (Sylvester order): the chain kernels transform in registers
    bool hadamard(const ggml_tensor * w) {
        auto & hadamard_ok = S.hadamard_ok;
        auto it = hadamard_ok.find(w->data);
        if (it != hadamard_ok.end()) {
            return it->second;
        }
        const size_t       N = w->ne[0];
        std::vector<float> h(N * N);
        S.upq->memcpy(h.data(), w->data, h.size() * sizeof(float)).wait();
        bool        ok = true;
        const float v  = 1.0f / std::sqrt((float) N);
        for (size_t i = 0; i < N && ok; ++i) {
            for (size_t k = 0; k < N; ++k) {
                const float e = (__builtin_popcountll(i & k) & 1) ? -v : v;
                if (!(std::fabs(h[i * N + k] - e) <= 1e-6f)) {
                    ok = false;
                    break;
                }
            }
        }
        hadamard_ok[w->data] = ok;
        return ok;
    }

    // MUL(a, w) L2_NORM SCALE [MUL_MAT(rot, .)] ending at `end` (a [n0, n1] tensor); the nodes go to chain
    struct clip_t {
        const ggml_tensor * a = nullptr, * w = nullptr, * rot = nullptr, * out = nullptr, * tau = nullptr;
        float               gain = 1.0f, eps = 0.0f;
    };
    bool clip(const ggml_tensor * end, int64_t n0, int rot_n, std::vector<const ggml_tensor *> & chain, clip_t & c) {
        const ggml_tensor * d = end;
        c.out                 = end;
        if (node_is(d, GGML_OP_MUL_MAT) && rot_n && leaf(d->src[0]) && cont_f32(d->src[0]) && d->src[0]->ne[0] == rot_n &&
            d->src[0]->ne[1] == rot_n && ggml_nelements(d->src[0]) == rot_n * rot_n) {
            c.rot = d->src[0];
            chain.push_back(d);
            if (!cont_f32(d) || !cont_f32(d->src[1]) || !hadamard(c.rot)) {
                return nope("clip rot shape");
            }
            d = root(d->src[1]);
        }
        if (node_is(d, GGML_OP_MUL) && (ggml_nelements(d->src[0]) == 1 || ggml_nelements(d->src[1]) == 1) && cont_f32(d)) {
            // times one value (the log-scaled position of the full-attention layers)
            const int s1 = ggml_nelements(d->src[1]) == 1 ? 1 : 0;
            c.tau        = d->src[s1];
            if (c.tau->type != GGML_TYPE_F32 || !cont_f32(d->src[1 - s1])) {
                return nope("clip tau");
            }
            chain.push_back(d);
            d = root(d->src[1 - s1]);
        }
        if (!node_is(d, GGML_OP_SCALE) || f_param(d, 1) != 0.0f || !cont_f32(d) || d->ne[0] != n0 || d->ne[2] != 1 || d->ne[3] != 1) {
            if (ch_debug() >= 3) {
                fprintf(stderr, "ink-chain:   clip: node %d %s %s [%lld,%lld,%lld] <- %s\n", idx(d), ggml_op_desc(d), d->name, (long long) d->ne[0],
                        (long long) d->ne[1], (long long) d->ne[2], d->src[0] ? ggml_op_desc(root(d->src[0])) : "-");
            }
            return nope("clip scale");
        }
        c.gain = f_param(d, 0);
        chain.push_back(d);
        const ggml_tensor * l2 = root(d->src[0]);
        if (!node_is(l2, GGML_OP_L2_NORM) || !cont_f32(l2) || l2->ne[0] != n0 || !ggml_are_same_shape(l2, d) || !cont_f32(d->src[0])) {
            return nope("clip l2");
        }
        c.eps = f_param(l2, 0);
        chain.push_back(l2);
        const ggml_tensor * mu = root(l2->src[0]);
        if (!node_is(mu, GGML_OP_MUL) || !cont_f32(mu) || !ggml_are_same_shape(mu, l2) || !cont_f32(l2->src[0])) {
            return nope("clip mul");
        }
        c.w = leaf(mu->src[1]) ? mu->src[1] : leaf(mu->src[0]) ? mu->src[0] : nullptr;
        c.a = c.w == mu->src[1] ? mu->src[0] : mu->src[1];
        if (!c.w || !cont_f32(c.w) || !cont_f32(c.a) || !ggml_are_same_shape(c.w, mu) || ggml_nelements(c.a) != ggml_nelements(mu) ||
            leaf(c.a)) {
            return nope("clip operands");
        }
        chain.push_back(mu);
        return true;
    }

    // SCALE(ADD(cur, SSM_CONV(CONCAT(past, cur^T), w))) with the CPY of the window into the state; `sc` is the SCALE
    struct conv_t {
        const ggml_tensor * cur = nullptr, * past = nullptr, * w = nullptr, * cpy = nullptr;
        const ggml_tensor * dyn = nullptr;  // dynamic taps: [4] per head of 128 channels, by lag (lag 0 is cur)
        float               scale = 1.0f;
        int64_t             C = 0;
    };
    bool conv(const ggml_tensor * sc, std::vector<const ggml_tensor *> & chain, conv_t & c) {
        if (!node_is(sc, GGML_OP_SCALE) || f_param(sc, 1) != 0.0f || !cont_f32(sc)) {
            return nope("conv scale");
        }
        const int64_t C = ggml_nelements(sc);
        c.C             = C;
        c.scale         = f_param(sc, 0);
        const ggml_tensor * ad = root(sc->src[0]);
        if (!node_is(ad, GGML_OP_ADD) || !cont_f32(ad) || ggml_nelements(ad) != C) {
            return nope("conv add");
        }
        const ggml_tensor * cv = root(ad->src[1]);
        c.cur                  = ad->src[0];
        // dynamic taps: ADD(., MUL(CONT(transposed window at one lag), tap of that lag)) around the convolution
        std::vector<const ggml_tensor *> terms, dchain;
        while (node_is(cv, GGML_OP_ADD) && terms.size() < 4) {
            const ggml_tensor * m = root(cv->src[1]);
            if (!node_is(m, GGML_OP_MUL) || !cont_f32(cv) || ggml_nelements(cv) != C) {
                return nope("conv dyn add");
            }
            terms.push_back(m);
            dchain.push_back(cv);
            cv = root(cv->src[0]);
        }
        if (!node_is(cv, GGML_OP_SSM_CONV) || !cont_f32(cv) || ggml_nelements(cv) != C || !cont_f32(c.cur) || ggml_nelements(c.cur) != C) {
            return nope("conv conv");
        }
        const ggml_tensor * cc = cv->src[0];
        c.w                    = cv->src[1];
        if (!node_is(cc, GGML_OP_CONCAT) || ggml_get_op_params_i32(cc, 0) != 0 || !cont_f32(cc) || cc->ne[0] != 4 || cc->ne[1] != C ||
            cc->ne[2] != 1 || cc->ne[3] != 1 || !leaf(c.w) || !cont_f32(c.w) || c.w->ne[0] != 4 || c.w->ne[1] != C ||
            ggml_nelements(c.w) != 4 * C) {
            return nope("conv concat");
        }
        c.past                 = cc->src[0];
        const ggml_tensor * xt = cc->src[1];
        if (c.past->type != GGML_TYPE_F32 || c.past->ne[0] != 3 || c.past->ne[1] != C || c.past->ne[2] != 1 || c.past->nb[0] != 4 ||
            c.past->nb[1] != 12 || xt->type != GGML_TYPE_F32 || xt->ne[0] != 1 || xt->ne[1] != C || xt->ne[2] != 1 || xt->nb[1] != 4 ||
            xt->data != c.cur->data) {
            return nope("conv window");
        }
        if (!terms.empty()) {
            const char * base = nullptr;
            int          seen = 0;
            if (terms.size() != 4 || C % 128 != 0) {
                return nope("conv dyn count");
            }
            for (const ggml_tensor * m : terms) {
                const ggml_tensor * ct  = root(m->src[0]);
                const ggml_tensor * tap = m->src[1];
                if (!node_is(ct, GGML_OP_CONT) || !cont_f32(ct) || ggml_nelements(ct) != C || !cont_f32(m) || ggml_nelements(m) != C ||
                    m->ne[0] != 128 || !cont_f32(m->src[0]) || root(ct->src[0]) != cc || ct->src[0]->ne[0] != C || ct->src[0]->nb[0] != 16 ||
                    tap->type != GGML_TYPE_F32 || tap->ne[0] != 1 || tap->ne[1] != C / 128 || tap->nb[1] != 16 || ggml_nelements(tap) != C / 128) {
                    return nope("conv dyn term");
                }
                const ptrdiff_t off = (const char *) ct->src[0]->data - (const char *) cc->data;
                if (off < 0 || off % 4 != 0 || off > 12) {
                    return nope("conv dyn window");
                }
                const int    lag = 3 - (int) (off / 4);
                const char * b   = (const char *) tap->data - 4 * lag;
                if ((seen >> lag & 1) || (base && b != base)) {
                    return nope("conv dyn lag");
                }
                seen |= 1 << lag;
                base  = b;
                if (lag == 0) {
                    c.dyn = tap;
                }
                dchain.push_back(m);
                dchain.push_back(ct);
            }
            chain.insert(chain.end(), dchain.begin(), dchain.end());
        }
        // the CPY of rows 1..3 of the window into the state
        for (int k = idx(cc) + 1; k < g->n_nodes && k < idx(cc) + 8; ++k) {
            const ggml_tensor * n = g->nodes[k];
            if (n->op == GGML_OP_CPY && root(n->src[0]) == cc) {
                c.cpy = n;
                break;
            }
        }
        bool rollback = false;
        if (!c.cpy) {
            // with rollback slots (speculative decoding): SET_ROWS(slots [3, K, C, 1], windows [3, 1, C, 1], slot order) with
            // one token: the one window is the plain state, written to slot 0 (slot order = K - 1 - arange(K) at K - 1)
            for (int k = idx(cc) + 1; k < g->n_nodes && k < idx(cc) + 8; ++k) {
                const ggml_tensor * n = g->nodes[k];
                if (n->op == GGML_OP_SET_ROWS && root(n->src[0]) == cc && idx(n) >= 0) {
                    const ggml_tensor * w  = n->src[0];
                    const ggml_tensor * so = n->src[1];
                    const ggml_tensor * ca = root(so);
                    const ggml_tensor * sb = ca && ca->op == GGML_OP_CPY ? root(ca->src[0]) : nullptr;
                    const ggml_tensor * ar = sb && sb->op == GGML_OP_SCALE ? root(sb->src[0]) : nullptr;
                    if (ch_debug() >= 3) {
                        fprintf(stderr, "ink-chain:   rollback store: w [%lld,%lld,%lld,%lld] nb %zu,%zu off %td n nb2 %zu so %d ca %s sb %s ar %s offs %zu users %zu %zu %zu idx %d %d %d\n",
                                (long long) w->ne[0], (long long) w->ne[1], (long long) w->ne[2], (long long) w->ne[3], w->nb[0], w->nb[2],
                                (const char *) w->data - (const char *) cc->data, n->nb[2], so->type == GGML_TYPE_I32, ca ? ggml_op_desc(ca) : "-",
                                sb ? ggml_op_desc(sb) : "-", ar ? ggml_op_desc(ar) : "-", so->view_offs, ca ? users_of(ca).size() : 0,
                                sb ? users_of(sb).size() : 0, ar ? users_of(ar).size() : 0, ca ? idx(ca) : -9, sb ? idx(sb) : -9, ar ? idx(ar) : -9);
                    }
                    if (w->type == GGML_TYPE_F32 && w->ne[0] == 3 && w->ne[1] == 1 && w->ne[2] == C && w->ne[3] == 1 && w->nb[0] == 4 &&
                        w->nb[2] == 16 && (const char *) w->data == (const char *) cc->data + 4 && n->type == GGML_TYPE_F32 && n->ne[0] == 3 &&
                        n->ne[2] == C && n->nb[0] == 4 && n->nb[2] == 12 && so->type == GGML_TYPE_I32 && ggml_nelements(so) == 1 && ar &&
                        ar->op == GGML_OP_ARANGE && ca->type == GGML_TYPE_I32 && f_param(ar, 0) == 0.0f && f_param(ar, 2) == 1.0f &&
                        f_param(sb, 0) == -1.0f && f_param(sb, 1) == (float) (ar->ne[0] - 1) && so->view_src == ca &&
                        so->view_offs == (size_t) (4 * (ar->ne[0] - 1)) && idx(ca) >= 0 && idx(sb) >= 0 && idx(ar) >= 0 &&
                        users_of(sb).size() == 1 && users_of(ar).size() == 1) {
                        c.cpy = n;
                        if (users_of(ca).size() <= 2 && users_of(ca).back() == k) {  // its own slot order (else one per graph, computed before)
                            chain.push_back(ca);
                            chain.push_back(sb);
                            chain.push_back(ar);
                        }
                    }
                    break;
                }
            }
            rollback = c.cpy != nullptr;
        }
        if (!rollback && (!c.cpy || c.cpy->src[0]->ne[0] != 3 || c.cpy->src[0]->ne[1] != C || c.cpy->src[0]->nb[0] != 4 || c.cpy->src[0]->nb[1] != 16 ||
            (const char *) c.cpy->src[0]->data != (const char *) cc->data + 4 || !cont_f32(c.cpy) || ggml_nelements(c.cpy) != 3 * C)) {
            return nope("conv cpy");
        }
        chain.push_back(sc);
        chain.push_back(ad);
        chain.push_back(cv);
        chain.push_back(cc);
        chain.push_back(c.cpy);
        return true;
    }

    // one of the KV rows of flash attention node F (which: 1 K, 2 V)
    std::vector<std::function<void()>> fill;
    bool kv_path(const ggml_tensor * F, int which, std::vector<const ggml_tensor *> & chain, std::vector<const ggml_tensor *> & outs,
                 kv_par & P) {
        const ggml_tensor * cache = root(F->src[which]);
        const ggml_tensor * sr    = nullptr;
        for (int k = idx(F) - 1; k >= 0 && k > idx(F) - 64; --k) {
            const ggml_tensor * n = g->nodes[k];
            if (n->op == GGML_OP_SET_ROWS && root(n) == cache) {
                sr = n;
                break;
            }
        }
        if (!sr) {
            return nope("kv no set_rows");
        }
        const ggml_tensor * x  = sr->src[0];
        const ggml_tensor * ix = sr->src[1];
        const bool          f16 = sr->type == GGML_TYPE_F16;
        const int64_t       C   = sr->ne[0];
        if ((sr->type != GGML_TYPE_Q8_0 && !f16) || C % 128 != 0 || C > 128 * 64 || !cont_f32(x) || ggml_nelements(x) != C ||
            ix->type != GGML_TYPE_I64 || ggml_nelements(ix) != 1 || !leaf(ix) || sr->nb[1] >= INT32_MAX ||
            (size_t) sr->nb[1] != (f16 ? 2 * (size_t) C : (size_t) C / 32 * 34)) {
            return nope("kv set_rows shape");
        }
        const ggml_tensor * d   = root(x);
        const ggml_tensor * rot = nullptr;
        const bool          isv = which == 2;
        if (node_is(d, GGML_OP_MUL_MAT) && leaf(d->src[0]) && d->src[0]->ne[0] == d->src[0]->ne[1]) {
            rot = d->src[0];
            if (!cont_f32(rot) || rot->ne[0] != (isv ? 64 : 128) || ggml_nelements(rot) != rot->ne[0] * rot->ne[0] || !cont_f32(d) ||
                !cont_f32(d->src[1]) || d->src[1]->ne[0] != rot->ne[0] || ggml_nelements(d) != C || !hadamard(rot)) {
                return nope("kv rot");
            }
            chain.push_back(d);
            d = root(d->src[1]);
        }
        const ggml_tensor * cs = nullptr;
        if (isv) {
            if (!node_is(d, GGML_OP_RMS_NORM) || !cont_f32(d) || d->ne[0] != 128 || ggml_nelements(d) != C || !cont_f32(d->src[0])) {
                return nope("v norm");
            }
            P.eps = f_param(d, 0);
            chain.push_back(d);
            cs = root(d->src[0]);
        } else {
            if (!node_is(d, GGML_OP_SCALE) || f_param(d, 1) != 0.0f || !cont_f32(d) || ggml_nelements(d) != C) {
                return nope("k gain");
            }
            P.gain = f_param(d, 0);
            chain.push_back(d);
            const ggml_tensor * l2 = root(d->src[0]);
            if (!node_is(l2, GGML_OP_L2_NORM) || !cont_f32(l2) || l2->ne[0] != 128 || ggml_nelements(l2) != C || !cont_f32(l2->src[0])) {
                return nope("k norm");
            }
            P.eps = f_param(l2, 0);
            chain.push_back(l2);
            cs = root(l2->src[0]);
        }
        conv_t cv;
        if (!conv(cs, chain, cv) || cv.C != C) {
            return nope("kv conv");
        }
        chain.push_back(sr);
        outs.push_back(sr);
        outs.push_back(cv.cpy);
        P.taps       = derive(cv.w, 0);
        P.rot        = rot != nullptr;
        P.kv_stride  = (int32_t) sr->nb[1];
        P.C          = (int32_t) C;
        P.f16        = f16;
        P.conv_scale = cv.scale;
        P.n          = (int32_t) (C / 128);
        fill.push_back([&P, cv, sr, ix]() {  // the pointers, once the plan is final (relocate)
            P.dyn   = cv.dyn ? (const float *) cv.dyn->data : nullptr;
            P.cur   = (const float *) cv.cur->data;
            P.past  = (const float *) cv.past->data;
            P.state = (float *) cv.cpy->data;
            P.kv    = (char *) sr->data;
            P.idx   = (const uint32_t *) ix->data;
        });
        return true;
    }

    // every chain node but the outputs is used inside the chain only
    bool users_ok(const std::set<const ggml_tensor *> & chain, const std::set<const ggml_tensor *> & outs) {
        for (const ggml_tensor * t : chain) {
            if (outs.count(t)) {
                continue;
            }
            if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
                return false;
            }
            for (int k : users_of(t)) {
                if (!chain.count(g->nodes[k])) {
                    return false;
                }
            }
        }
        return true;
    }

    // The graph allocator gave node n a buffer that a chain still reads when it runs at its last node (the buffer was
    // free in graph order). n gets a buffer of its own for this compute: its data pointer and those of its views
    // change until ggml_sycl_chain_finish.
    // a buffer of the plan's own, the same one at the same place of every plan of this graph shape
    char * scratch(size_t nb) {
        if (S.n_scratch == S.scratch.size()) {
            S.scratch.push_back({ nullptr, 0 });
        }
        auto & sc = S.scratch[S.n_scratch++];
        if (sc.second < nb) {
            // The old one stays: a recorded SYCL graph (there is one per graph key) may still use it. Sizes that grow
            // with the context (the attention partials) grow by powers of two, so what is left behind stays below
            // the size in use.
            size_t cap = 4096;
            while (cap < nb) {
                cap *= 2;
            }
            sc.first  = (char *) sycl::malloc_device(cap, *S.upq);
            sc.second = cap;
        }
        return sc.first;
    }
    bool relocate(const ggml_tensor * n) {
        if (n->view_src || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !n->data) {
            return false;
        }
        const ptrdiff_t delta = scratch(ggml_nbytes(n) + 256) - (char *) n->data;
        auto            move  = [&](ggml_tensor * t) {
            if (t == n || t->view_src == n) {
                S.undo.push_back({ t, t->data });
                t->data = (char *) t->data + delta;
            }
        };
        move(const_cast<ggml_tensor *>(n));
        auto vi = views.find(n);
        if (vi != views.end()) {
            for (ggml_tensor * v : vi->second) {
                move(v);
            }
        }
        S.n_reloc++;
        return true;
    }

    // fills first / last / nodes / outs / ext / between of a plan and checks that the chain may run at its last node
    // run_at: the chain node where the kernel runs when that is not the last one (outputs whose nodes come later are
    // written early, into buffers of their own)
    bool finish(const std::vector<const ggml_tensor *> & chain_v, const std::vector<const ggml_tensor *> & outs_v, ch_plan & P,
                const ggml_tensor * run_at = nullptr) {
        std::set<const ggml_tensor *> chain(chain_v.begin(), chain_v.end()), outs(outs_v.begin(), outs_v.end());
        if (chain.size() != chain_v.size()) {
            return nope("node twice");
        }
        for (const ggml_tensor * t : chain) {
            const int k = idx(t);
            if (k < 0 || S.role[k] != -1 || !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                return nope("node taken");
            }
            P.nodes.push_back(k);
        }
        std::sort(P.nodes.begin(), P.nodes.end());
        P.first = P.nodes.front();
        P.last  = run_at ? idx(run_at) : P.nodes.back();
        if (!users_ok(chain, outs)) {
            return nope("users outside");
        }
        for (int k : P.nodes) {
            if (k > P.last && outs.count(g->nodes[k]) && !relocate(g->nodes[k])) {
                return nope("early output");
            }
        }
        std::vector<ch_range> writes;
        for (const ggml_tensor * t : outs) {
            P.outs.push_back(idx(t));
        }
        std::sort(P.outs.begin(), P.outs.end());
        for (int k : P.outs) {
            writes.push_back(rng(g->nodes[k]));
        }
        for (size_t a = 0; a < writes.size(); ++a) {
            for (size_t b = a + 1; b < writes.size(); ++b) {
                if (overlap(writes[a], writes[b])) {
                    if (!relocate(g->nodes[P.outs[b]])) {
                        return nope("outputs overlap");
                    }
                    writes[b] = rng(g->nodes[P.outs[b]]);
                }
            }
        }
        for (int k : P.nodes) {
            const ggml_tensor * n = g->nodes[k];
            for (int s = 0; s < GGML_MAX_SRC && n->src[s]; ++s) {
                const ggml_tensor * r = root(n->src[s]);
                if (chain.count(r)) {
                    continue;
                }
                if (n->op == GGML_OP_SET_ROWS && s >= 2) {
                    continue;  // the cache itself
                }
                if (n->op == GGML_OP_CPY && s == 1) {
                    continue;  // the destination
                }
                for (const ch_range & w : writes) {
                    if (overlap(rng(n->src[s]), w) && (idx(r) < 0 || !relocate(r) || overlap(rng(n->src[s]), w))) {
                        return nope("output over an input");
                    }
                }
                if (idx(r) >= 0 && S.owner[idx(r)] >= 0 && S.plans[S.owner[idx(r)]].last >= P.last) {
                    return nope("input from a later chain");
                }
                P.ext.push_back({ n->src[s], k });
            }
        }
        for (const ch_plan & o : S.plans) {
            if (&o == &P || o.last >= P.last) {
                continue;
            }
            for (const auto & e : o.ext) {
                if (chain.count(root(e.first))) {
                    return nope("read by an earlier chain");
                }
            }
        }
        for (int k = P.first; k <= P.last; ++k) {
            const ggml_tensor * n = g->nodes[k];
            if (is_view_or_noop(n) || !(n->flags & GGML_TENSOR_FLAG_COMPUTE) || chain.count(n)) {
                continue;
            }
            if (S.role[k] != -1) {
                // a node of an earlier chain: only what that chain writes matters here, and only where it lands on
                // something this chain still reads (it is then moved)
                const ch_plan & o = S.plans[S.owner[k]];
                if (o.last >= P.first && std::count(o.outs.begin(), o.outs.end(), k)) {
                    for (const auto & e : P.ext) {
                        if (overlap(rng(n), rng(e.first)) && k > idx(root(e.first)) && (!relocate(n) || overlap(rng(n), rng(e.first)))) {
                            return nope("span crosses a chain");
                        }
                    }
                }
                continue;
            }
            P.between.push_back(k);
            ch_range w     = rng(n);
            bool     clobs = false;
            for (const auto & e : P.ext) {
                clobs = clobs || (overlap(w, rng(e.first)) && k > idx(root(e.first)));
            }
            if (clobs && relocate(n)) {
                w = rng(n);
            }
            for (const auto & e : P.ext) {
                if (overlap(w, rng(e.first)) && k > idx(root(e.first))) {
                    if (ch_debug() >= 3) {
                        fprintf(stderr, "ink-chain:   span %d..%d: node %d %s %s [%lld] overwrites the input of node %d %s (made by %d %s %s)\n",
                                P.first, P.last, k, ggml_op_desc(n), n->name, (long long) ggml_nelements(n), e.second,
                                ggml_op_desc(g->nodes[e.second]), idx(root(e.first)), ggml_op_desc(root(e.first)), root(e.first)->name);
                    }
                    return nope("input overwritten in span");
                }
            }
            for (size_t oi = 0; oi < writes.size(); ++oi) {
                const ch_range & o = writes[oi];
                if (k < P.outs[oi]) {
                    continue;  // before the node that writes it in graph order: nothing changes for n
                }
                if (overlap(w, o)) {
                    if (ch_debug() >= 3) {
                        fprintf(stderr, "ink-chain:   span %d..%d: node %d %s %s [%lld] overwrites a chain output\n", P.first, P.last, k,
                                ggml_op_desc(n), n->name, (long long) ggml_nelements(n));
                    }
                    return nope("output overwritten in span");
                }
                for (int s = 0; s < GGML_MAX_SRC && n->src[s]; ++s) {
                    if (overlap(rng(n->src[s]), o)) {
                        return nope("output read in span");
                    }
                }
            }
        }
        return true;
    }

    // the attention prep of the flash attention node F
    bool attn_prep(const ggml_tensor * F, ch_plan & P) {
        if (!F->src[0] || !F->src[1] || !F->src[2] || !F->src[6]) {
            return nope("fa shape");
        }
        std::vector<const ggml_tensor *> chain, outs;
        attn_prep_kernel &               A = P.attn;
        // Q
        clip_t qc;
        if (!clip(root(F->src[0]), 128, 128, chain, qc) || qc.out->ne[2] != 1 || qc.out->ne[3] != 1) {
            return nope("q");
        }
        A.Q.w     = (const float *) qc.w->data;
        A.Q.rot   = qc.rot != nullptr;
        A.Q.gain  = qc.gain;
        A.Q.eps   = qc.eps;
        A.Q.n     = (int32_t) qc.out->ne[1];
        outs.push_back(qc.out);
        // the table
        const ggml_tensor * sb = root(F->src[6]);
        if (!node_is(sb, GGML_OP_SUB) || !cont_f32(sb)) {
            return nope("table sub");
        }
        const ggml_tensor * mm    = root(sb->src[0]);
        const ggml_tensor * sinks = sb->src[1];
        if (!node_is(mm, GGML_OP_MUL_MAT) || !cont_f32(mm) || !ggml_are_same_shape(mm, sb) || !cont_f32(sb->src[0]) || mm->ne[1] != 24 ||
            mm->ne[2] != 1 || mm->ne[3] != 1 || !cont_f32(sinks) || sinks->ne[0] != 1 || sinks->ne[1] != 24 || ggml_nelements(sinks) != 24) {
            return nope("table mm");
        }
        const ggml_tensor * pad = mm->src[0];
        if (!node_is(pad, GGML_OP_PAD) || !cont_f32(pad) || pad->ne[0] != 16 || pad->ne[1] != mm->ne[0] || pad->ne[2] != 1 ||
            pad->ne[3] != 1 || !leaf(pad->src[0]) || !cont_f32(pad->src[0]) || pad->src[0]->ne[0] != 16 || pad->src[0]->ne[1] > pad->ne[1] ||
            pad->src[0]->ne[2] != 1 || pad->src[0]->ne[3] != 1) {
            return nope("table pad");
        }
        for (int k = 0; k < 8; ++k) {  // lp0 rp0 lp1 rp1 ..: rows appended only
            const int32_t v = ggml_get_op_params_i32(pad, k);
            if (k == 3 ? v != pad->ne[1] - pad->src[0]->ne[1] : v != 0) {
                return nope("table pad params");
            }
        }
        chain.push_back(sb);
        chain.push_back(mm);
        chain.push_back(pad);
        clip_t rc;
        if (!clip(root(mm->src[1]), 16, 0, chain, rc) || rc.out->ne[1] != 24 || !cont_f32(mm->src[1])) {
            return nope("r");
        }
        A.R.w      = (const float *) rc.w->data;
        A.R.bias_t = derive(pad->src[0], 2, pad->ne[1]);
        A.R.gain   = rc.gain;
        A.R.eps    = rc.eps;
        A.R.drows  = (int32_t) pad->ne[1];
        A.R.n      = (A.R.drows + 15) / 16;
        outs.push_back(sb);
        // K and V
        if (!kv_path(F, 1, chain, outs, A.K) || !kv_path(F, 2, chain, outs, A.V)) {
            return nope("kv");
        }
        // The gate projection that follows the attention (a regular mat-vec kernel) runs right before this chain, so that
        // this chain and the attention chain run back to back: a kernel built for 256 registers after one built for
        // 128, or the other way round, costs ~2 us.
        static const bool gate_early = !getenv("GGML_SYCL_CHAIN_GATE") || atoi(getenv("GGML_SYCL_CHAIN_GATE"));
        const ggml_tensor * gm = nullptr;
        if (gate_early && (ch_mask() & 4)) {
            const ggml_tensor * u = single_user(F);
            if (u && u->op == GGML_OP_MUL_MAT && root(u->src[1]) == F && leaf(u->src[0])) {
                u = single_user(u);
            }
            for (int s2 = 0; u && u->op == GGML_OP_MUL && s2 < 2; ++s2) {
                const ggml_tensor * sg = root(u->src[s2]);
                if (!node_is(sg, GGML_OP_UNARY) || ggml_get_unary_op(sg) != GGML_UNARY_OP_SIGMOID) {
                    continue;
                }
                const ggml_tensor * c = root(sg->src[0]);
                if (node_is(c, GGML_OP_MUL_MAT) && leaf(c->src[0]) && S.role[idx(c)] == -1 && idx(c) > idx(F) && !c->view_src &&
                    !(c->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    const ggml_tensor * r = root(c->src[1]);
                    if (leaf(r) || (idx(r) >= 0 && idx(r) < idx(sb))) {
                        gm = c;
                    }
                }
            }
        }
        if (gm) {
            chain.push_back(gm);
            outs.push_back(gm);
            P.pre.push_back(idx(gm));
        }
        P.kind = 1;
        if (!finish(chain, outs, P, sb)) {
            return false;
        }
        fill.push_back([&A, qc, rc, sinks, sb]() {
            A.Q.q     = (const float *) qc.a->data;
            A.Q.tau   = qc.tau ? (const float *) qc.tau->data : nullptr;
            A.R.tau   = rc.tau ? (const float *) rc.tau->data : nullptr;
            A.Q.dst   = (float *) qc.out->data;
            A.R.r     = (const float *) rc.a->data;
            A.R.sinks = (const float *) sinks->data;
            A.R.dst   = (float *) sb->data;
        });
        {  // GGML_SYCL_CHAIN_ABL=mask: timing ablation only (1 no K/V, 2 no Q, 4 no table, 8 no K, 16 no V)
            static const int abl = getenv("GGML_SYCL_CHAIN_ABL") ? atoi(getenv("GGML_SYCL_CHAIN_ABL")) : 0;
            if (abl & (1 | 8)) {
                A.K.n = 0;
            }
            if (abl & (1 | 16)) {
                A.V.n = 0;
            }
            if (abl & 2) {
                A.Q.n = 0;
            }
            if (abl & 4) {
                A.R.n = 0;
            }
        }
        P.nwg = std::max(1, A.K.n + A.V.n + A.Q.n + A.R.n);
        return true;
    }

    // the only compute node that reads t (through views), or null
    const ggml_tensor * single_user(const ggml_tensor * t) const {
        const ggml_tensor * u = nullptr;
        for (int k : users_of(t)) {
            if (u && u != g->nodes[k]) {
                return nullptr;
            }
            u = g->nodes[k];
        }
        return u;
    }
    bool used_outside(const ggml_tensor * t, const std::vector<const ggml_tensor *> & chain) const {
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return true;
        }
        for (int k : users_of(t)) {
            if (std::find(chain.begin(), chain.end(), g->nodes[k]) == chain.end()) {
                return true;
            }
        }
        return false;
    }

    // the depth mix whose SOFT_MAX is sm:
    //   [CONCAT CPY SSM_CONV ADD SCALE [ADD(resid)]] RMS_NORM CONCAT(stack, .) MUL_MAT(., query) SOFT_MAX CONT MUL_MAT [CONT] RMS_NORM MUL(w)
    bool mix(const ggml_tensor * sm, ch_plan & P) {
        std::vector<const ggml_tensor *> chain, outs;
        mix_par &                        M = P.mixp;
        if (sm->src[1] || f_param(sm, 1) != 0.0f || !sm->src[0]) {
            return nope("mix softmax");
        }
        const ggml_tensor * sc = root(sm->src[0]);
        if (!node_is(sc, GGML_OP_MUL_MAT) || !cont_f32(sm) || !cont_f32(sc)) {
            return nope("mix scores");
        }
        const ggml_tensor * states = sc->src[0];
        const ggml_tensor * query  = sc->src[1];
        if (!node_is(states, GGML_OP_CONCAT) || ggml_get_op_params_i32(states, 0) != 1 || !cont_f32(states) || states->ne[2] != 1 ||
            states->ne[3] != 1 || states->ne[1] < 2 || states->ne[1] > 5 || states->ne[0] % 64 != 0 || states->ne[0] > 64 * 48 ||
            !leaf(query) || !cont_f32(query) || query->ne[0] != states->ne[0] || query->ne[1] < 1 || query->ne[1] > 4 ||
            ggml_nelements(query) != states->ne[0] * query->ne[1] || ggml_nelements(sc) != states->ne[1] * query->ne[1] ||
            sc->ne[0] != states->ne[1] || ggml_nelements(sm) != ggml_nelements(sc) || sm->ne[0] != sc->ne[0]) {
            if (ch_debug() >= 3) {
                std::string us;
                const ggml_tensor * mo2 = single_user(sm);
                for (int k = 0; mo2 && k < g->n_nodes; ++k) {
                    const ggml_tensor * n = g->nodes[k];
                    for (int s2 = 0; s2 < GGML_MAX_SRC && n->src[s2] && !is_view_or_noop(n); ++s2) {
                        if (root(n->src[s2]) == mo2) {
                            const ggml_tensor * u2 = single_user(n);
                            const ggml_tensor * u3 = u2 ? single_user(u2) : nullptr;
                            us += std::string(" ") + ggml_op_desc(n) + ">" + (u2 ? ggml_op_desc(u2) : "?") + ">" + (u3 ? ggml_op_desc(u3) : "?");
                        }
                    }
                }
                fprintf(stderr, "ink-chain:   mixq at %d: states %s [%lld,%lld] query [%lld,%lld] x from %s; users of the sum:%s\n", idx(sm),
                        ggml_op_desc(states), (long long) states->ne[0], (long long) states->ne[1], (long long) query->ne[0],
                        (long long) query->ne[1], states->op == GGML_OP_CONCAT ? ggml_op_desc(root(root(states->src[1])->src[0])) : "-",
                        us.c_str());
            }
            return nope("mix states");
        }
        const int64_t       C     = states->ne[0], n = states->ne[1], nq = query->ne[1];
        {
            static const int maxq = getenv("GGML_SYCL_CHAIN_MAXQ") ? atoi(getenv("GGML_SYCL_CHAIN_MAXQ")) : 4;
            if (nq > maxq) {
                return nope("mix queries");
            }
        }
        const ggml_tensor * stack = states->src[0];
        const ggml_tensor * nc    = root(states->src[1]);
        if (!cont_f32(stack) || stack->ne[0] != C || ggml_nelements(stack) != C * (n - 1) || !node_is(nc, GGML_OP_RMS_NORM) ||
            !cont_f32(nc) || nc->ne[0] != C || ggml_nelements(nc) != C || !cont_f32(states->src[1]) || !cont_f32(nc->src[0]) ||
            root(stack) == nc) {
            return nope("mix stack");
        }
        // the weighted sum
        const ggml_tensor * mo = nullptr;
        for (int k = idx(sm) + 1; k < g->n_nodes && k < idx(sm) + 8; ++k) {
            if (g->nodes[k]->op == GGML_OP_MUL_MAT && root(g->nodes[k]->src[0]) == sm) {
                mo = g->nodes[k];
                break;
            }
        }
        if (!mo || !cont_f32(mo) || ggml_nelements(mo) != C * nq || mo->ne[0] != nq) {
            return nope("mix sum");
        }
        const ggml_tensor * ct = mo->src[1];
        if (!node_is(ct, GGML_OP_CONT) || root(ct->src[0]) != states || ct->ne[0] != n || ct->ne[1] != C || ggml_nelements(ct) != n * C ||
            ct->src[0]->nb[0] != (size_t) (4 * C) || ct->src[0]->nb[1] != 4) {
            return nope("mix cont");
        }
        // the tail. One query: [CONT] RMS_NORM MUL(w); else the mix itself is the result, or up to three CONT copies of
        // it. Several: a CONT of each row, all followed by RMS_NORM MUL(w) or the CONTs are the results.
        std::vector<const ggml_tensor *> dsts;  // one query: the copies; several: by query (null: unused)
        const ggml_tensor *              n2 = nullptr;
        const ggml_tensor *              nws[4] = { nullptr, nullptr, nullptr, nullptr };
        auto norm_tail = [&](const ggml_tensor * t, const ggml_tensor *& w) -> const ggml_tensor * {
            const ggml_tensor * fm = t && t->op == GGML_OP_RMS_NORM && cont_f32(t) && t->ne[0] == C && ggml_nelements(t) == C ? single_user(t) : nullptr;
            if (fm && fm->op == GGML_OP_MUL && cont_f32(fm) && ggml_nelements(fm) == C) {
                w = root(fm->src[0]) == t ? fm->src[1] : fm->src[0];
                if (leaf(w) && cont_f32(w) && ggml_nelements(w) == C) {
                    return fm;
                }
            }
            return nullptr;
        };
        if (nq == 1) {
            std::vector<const ggml_tensor *> tc;
            const ggml_tensor *              t = single_user(mo);
            if (t && t->op == GGML_OP_CONT && cont_f32(t) && ggml_nelements(t) == C && ggml_nelements(t->src[0]) == C && cont_f32(t->src[0])) {
                tc.push_back(t);
                t = single_user(t);
            }
            if (const ggml_tensor * fm = norm_tail(t, nws[0])) {
                n2 = t;
                tc.push_back(n2);
                tc.push_back(fm);
                dsts.push_back(fm);
                chain.insert(chain.end(), tc.begin(), tc.end());
            }
            if (!n2) {
                // all users are CONT copies (at most three)?
                bool all_cont = true;
                for (int k : users_of(mo)) {
                    const ggml_tensor * u = g->nodes[k];
                    for (int s2 = 0; s2 < GGML_MAX_SRC && u->src[s2] && !is_view_or_noop(u); ++s2) {
                        if (root(u->src[s2]) == mo) {
                            if (u->op == GGML_OP_CONT && cont_f32(u) && ggml_nelements(u) == C && ggml_nelements(u->src[0]) == C &&
                                cont_f32(u->src[0]) && dsts.size() < 3) {
                                dsts.push_back(u);
                            } else {
                                all_cont = false;
                            }
                        }
                    }
                }
                if (!all_cont || dsts.empty()) {
                    dsts.assign(1, mo);
                } else {
                    chain.insert(chain.end(), dsts.begin(), dsts.end());
                }
            }
        } else {
            const ggml_tensor * cts[4] = { nullptr, nullptr, nullptr, nullptr };
            for (int k : users_of(mo)) {
                const ggml_tensor * u = g->nodes[k];
                for (int s2 = 0; s2 < GGML_MAX_SRC && u->src[s2] && !is_view_or_noop(u); ++s2) {
                    if (root(u->src[s2]) != mo) {
                        continue;
                    }
                    const ggml_tensor * v  = u->src[s2];
                    const ptrdiff_t     of = (const char *) v->data - (const char *) mo->data;
                    if (u->op != GGML_OP_CONT || !cont_f32(u) || ggml_nelements(u) != C || v->ne[0] != 1 || v->ne[1] != C ||
                        ggml_nelements(v) != C || v->nb[1] != (size_t) (4 * nq) || of < 0 || of % 4 != 0 || of / 4 >= nq || cts[of / 4]) {
                        return nope("mix rows");
                    }
                    cts[of / 4] = u;
                }
            }
            const ggml_tensor * fms[4] = { nullptr, nullptr, nullptr, nullptr };
            bool                all_norm = true;
            for (int j = 0; j < nq; ++j) {
                if (cts[j]) {
                    const ggml_tensor * t = single_user(cts[j]);
                    fms[j]                = norm_tail(t, nws[j]);
                    all_norm              = all_norm && fms[j] && (!n2 || f_param(t, 0) == f_param(n2, 0));
                    n2                    = fms[j] ? t : n2;
                }
            }
            if (!all_norm) {
                n2 = nullptr;
            }
            for (int j = 0; j < nq; ++j) {
                dsts.push_back(!cts[j] ? nullptr : n2 ? fms[j] : cts[j]);
                if (cts[j]) {
                    chain.push_back(cts[j]);
                    if (n2) {
                        chain.push_back(single_user(cts[j]));
                        chain.push_back(fms[j]);
                    }
                }
            }
        }
        // the normalised x may be another chain's already (the mix of the loop messages reads the same one)
        const bool normed = S.role[idx(nc)] != -1;
        for (const ggml_tensor * c : { sm, sc, states, mo, ct }) {
            chain.push_back(c);
        }
        if (!normed) {
            chain.push_back(nc);
        }
        const ggml_tensor * first_dst = nullptr;
        int                 n_dst     = 0;
        for (const ggml_tensor * d : dsts) {
            if (d) {
                outs.push_back(d);
                n_dst++;
                first_dst = !first_dst || idx(d) < idx(first_dst) ? d : first_dst;
            }
        }
        if (!n_dst) {
            return nope("mix unused");
        }
        // the front: x = [resid +] conv, or anything
        const ggml_tensor * x     = root(nc->src[0]);
        const ggml_tensor * resid = nullptr;
        conv_t              cv;
        bool                has_conv = false;
        if (!normed) {
            std::vector<const ggml_tensor *> cc;
            if (node_is(x, GGML_OP_ADD) && cont_f32(x) && ggml_nelements(x) == C) {
                for (int s = 0; s < 2 && !has_conv; ++s) {
                    cc.clear();
                    const ggml_tensor * o = x->src[1 - s];
                    if (root(x->src[s])->op == GGML_OP_SCALE && cont_f32(o) && ggml_nelements(o) == C && conv(root(x->src[s]), cc, cv) &&
                        cv.C == C && !cv.dyn && !used_outside(root(x->src[s]), { x })) {
                        has_conv = true;
                        resid    = o;
                        cc.push_back(x);
                    }
                }
            }
            if (!has_conv) {
                cc.clear();
                if (node_is(x, GGML_OP_SCALE) && conv(x, cc, cv) && cv.C == C && !cv.dyn) {
                    has_conv = true;
                }
            }
            if (has_conv) {
                chain.insert(chain.end(), cc.begin(), cc.end());
                outs.push_back(cv.cpy);
            }
        }
        // cur as the expert sum of the MoE layer before (GGML_SYCL_CHAIN bit 512): its nodes join the chain
        const ggml_tensor * es[5] = { nullptr, nullptr, nullptr, nullptr, nullptr };
        if (has_conv && (ch_mask() & 512) && C == 64 * (C / 64)) {
            const ggml_tensor * cur = root(cv.cur);
            const int           ic  = idx(cur);
            for (int k = ic - 1; ic > 0 && k >= 0 && k > ic - 24; --k) {
                if (g->nodes[k]->op != GGML_OP_REPEAT) {
                    continue;
                }
                int                 ix[40], n_ix = 0;
                const ggml_tensor * t[5];
                if (!ggml_sycl_ink_scale_sum_match(g, k, ix, &n_ix, t) || t[4] != cur) {
                    break;
                }
                const ggml_tensor * mm = t[0], * w = t[1], * ids = t[3];
                bool                ok = mm->ne[1] == 8 && mm->ne[2] == 1 && mm->ne[0] == C && cont_f32(mm) && ids->type == GGML_TYPE_I32 &&
                          ids->nb[0] == 4 && ggml_nelements(w) == 8 && cont_f32(w) && cont_f32(t[2]);
                std::vector<const ggml_tensor *> all = chain;
                for (int j = 0; ok && j < n_ix; ++j) {
                    ok = S.role[ix[j]] == -1;
                    all.push_back(g->nodes[ix[j]]);
                }
                if (ok && !used_outside(cur, all)) {
                    for (int j = 0; j < n_ix; ++j) {
                        chain.push_back(g->nodes[ix[j]]);
                    }
                    for (int j = 0; j < 4; ++j) {
                        es[j] = t[j];
                    }
                }
                break;
            }
        }
        const bool x_out = has_conv && used_outside(x, chain);
        if (x_out) {
            outs.push_back(x);
        }
        const bool nc_out = !normed && used_outside(nc, chain);
        if (nc_out) {
            outs.push_back(nc);
        }
        M.C          = (int32_t) C;
        M.nb         = (int32_t) (n - 1);
        M.nq         = (int32_t) nq;
        M.normed     = normed;
        M.nt         = (int32_t) (C / 64);
        M.sm_scale   = f_param(sm, 0);
        M.eps1       = f_param(nc, 0);
        M.eps2       = n2 ? f_param(n2, 0) : 0.0f;
        M.tail       = n2 != nullptr;
        M.conv_scale = has_conv ? cv.scale : 1.0f;
        M.taps       = has_conv ? derive(cv.w, 0) : nullptr;
        P.kind       = 2;
        P.nwg        = 1;
        if (!finish(chain, outs, P, n_dst > 1 ? first_dst : nullptr)) {
            return false;
        }
        const ggml_tensor * xin = normed ? states->src[1] : nc->src[0];
        const std::vector<const ggml_tensor *> nwv(nws, nws + 4);
        const std::vector<const ggml_tensor *> esv(es, es + 4);
        fill.push_back([&M, has_conv, cv, resid, x, x_out, xin, stack, query, nc, nc_out, nwv, dsts, nq, esv]() {
            M.cur    = has_conv ? (const float *) cv.cur->data : nullptr;
            M.es_mm    = esv[0] ? (const float *) esv[0]->data : nullptr;
            M.es_w     = esv[0] ? (const float *) esv[1]->data : nullptr;
            M.es_scale = esv[0] ? (const float *) esv[2]->data : nullptr;
            M.es_ids   = esv[0] ? (const int32_t *) esv[3]->data : nullptr;
            M.past   = has_conv ? (const float *) cv.past->data : nullptr;
            M.state  = has_conv ? (float *) cv.cpy->data : nullptr;
            M.resid  = resid ? (const float *) resid->data : nullptr;
            M.x_in   = (const float *) xin->data;
            M.x_out  = x_out ? (float *) x->data : nullptr;
            M.stack  = (const float *) stack->data;
            M.query  = (const float *) query->data;
            M.nc_out = nc_out ? (float *) nc->data : nullptr;
            for (int j = 0; j < 4; ++j) {
                M.nw[j]  = nwv[j] ? (const float *) nwv[j]->data : nullptr;
                M.dst[j] = nq > 1 && j < (int) dsts.size() && dsts[j] ? (float *) dsts[j]->data : nullptr;
            }
            if (nq == 1) {
                M.dst[0] = (float *) dsts[0]->data;
                M.dst2   = dsts.size() > 1 ? (float *) dsts[1]->data : nullptr;
                M.dst3   = dsts.size() > 2 ? (float *) dsts[2]->data : nullptr;
            }
        });
        return true;
    }

    // flash attention F with what follows it: [MUL_MAT(H64, .)] [MUL(., SIGMOID(gate))]
    bool attn(const ggml_tensor * F, ch_plan & P) {
        const ggml_tensor * Q = F->src[0], * K = F->src[1], * V = F->src[2], * mask = F->src[3], * sinks = F->src[4], * table = F->src[6],
                          * ix = F->src[7];
        if (!Q || !K || !V || !table || !ix || F->src[5]) {
            return nope("fa srcs");
        }
        const int64_t H = Q->ne[2], Hkv = K->ne[2], n_kv = K->ne[1];
        const bool    q8 = K->type == GGML_TYPE_Q8_0;
        static const int64_t max_kv = getenv("GGML_SYCL_CHAIN_FA_KV") ? atoll(getenv("GGML_SYCL_CHAIN_FA_KV")) : 262144;
        if (Q->ne[1] * Q->ne[3] != 1 || Q->ne[0] != 128 || K->ne[0] != 128 || V->ne[0] != 128 || K->type != V->type ||
            (!q8 && K->type != GGML_TYPE_F16) || H != 3 * Hkv || Hkv < 1 || Hkv > 64 || V->ne[2] != Hkv || V->ne[1] != n_kv || K->ne[3] != 1 ||
            V->ne[3] != 1 || n_kv < 1 || n_kv > max_kv || K->nb[1] % 4 || V->nb[1] % 4 || K->nb[2] % 4 || V->nb[2] % 4 ||
            ((uintptr_t) K->data % 4) || ((uintptr_t) V->data % 4) || K->nb[1] >= (1 << 20) || V->nb[1] >= (1 << 20) || !cont_f32(Q) ||
            ggml_nelements(Q) != 128 * H || !cont_f32(F) || ggml_nelements(F) != 128 * H || F->ne[0] != 128 ||
            (mask && (mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask) || ggml_nelements(mask) != n_kv || ((uintptr_t) mask->data % 4))) ||
            ix->type != GGML_TYPE_I32 || !ggml_is_contiguous(ix) || ggml_nelements(ix) != n_kv || !cont_f32(table) || table->ne[1] != H ||
            ggml_nelements(table) != table->ne[0] * H || (sinks && (!cont_f32(sinks) || ggml_nelements(sinks) != H))) {
            if (ch_debug() >= 3) {
                fprintf(stderr, "ink-chain:   fa: Q [%lld,%lld,%lld,%lld] K %s [%lld,%lld,%lld,%lld] nb %zu,%zu mask %s [%lld,%lld,%lld,%lld] c%d idx %s [%lld,%lld] c%d table [%lld,%lld]\n",
                        (long long) Q->ne[0], (long long) Q->ne[1], (long long) Q->ne[2], (long long) Q->ne[3], ggml_type_name(K->type),
                        (long long) K->ne[0], (long long) K->ne[1], (long long) K->ne[2], (long long) K->ne[3], K->nb[1], K->nb[2],
                        mask ? ggml_type_name(mask->type) : "-", mask ? (long long) mask->ne[0] : 0, mask ? (long long) mask->ne[1] : 0,
                        mask ? (long long) mask->ne[2] : 0, mask ? (long long) mask->ne[3] : 0, mask ? (int) ggml_is_contiguous(mask) : 0,
                        ggml_type_name(ix->type), (long long) ix->ne[0], (long long) ix->ne[1], (int) ggml_is_contiguous(ix),
                        (long long) table->ne[0], (long long) table->ne[1]);
            }
            return nope("fa shape");
        }
        std::vector<const ggml_tensor *> chain = { F }, outs;
        const ggml_tensor *              y     = F;
        const ggml_tensor *              u     = single_user(F);
        bool                             unrot = false;
        if (u && u->op == GGML_OP_MUL_MAT && root(u->src[1]) == F && leaf(u->src[0]) && cont_f32(u->src[0]) && u->src[0]->ne[0] == 64 &&
            u->src[0]->ne[1] == 64 && ggml_nelements(u->src[0]) == 64 * 64 && cont_f32(u) && ggml_nelements(u) == 128 * H &&
            cont_f32(u->src[1]) && u->src[1]->ne[0] == 64 && hadamard(u->src[0])) {
            unrot = true;
            y     = u;
            chain.push_back(u);
            u = single_user(u);
        }
        const ggml_tensor * gate = nullptr;
        if (u && u->op == GGML_OP_MUL && cont_f32(u) && ggml_nelements(u) == 128 * H) {
            const ggml_tensor * o  = root(u->src[0]) == y ? u->src[1] : u->src[0];
            const ggml_tensor * sg = root(o);
            if (node_is(sg, GGML_OP_UNARY) && ggml_get_unary_op(sg) == GGML_UNARY_OP_SIGMOID && cont_f32(sg) && ggml_nelements(sg) == 128 * H &&
                cont_f32(o) && cont_f32(sg->src[0]) && single_user(sg) == u && root(u->src[0]) != root(u->src[1])) {
                gate = sg->src[0];
                chain.push_back(sg);
                chain.push_back(u);
                y = u;
            }
        }
        outs.push_back(y);
        fa_par & A = P.fap;
        A.n_kv     = (int32_t) n_kv;
        A.n_blk    = (int32_t) ((n_kv + 255) / 256);
        A.n_bins   = (int32_t) table->ne[0];
        A.nbk1     = (int32_t) K->nb[1];
        A.nbk2     = (int32_t) K->nb[2];
        A.nbv1     = (int32_t) V->nb[1];
        A.nbv2     = (int32_t) V->nb[2];
        A.unrot    = unrot;
        A.Hkv      = (int32_t) Hkv;
        {  // a 256-byte read at the last head of the last row must stay inside the cache
            const ggml_tensor * kr = root(K), * vr = root(V);
            const char *        ke = (const char *) K->data + (n_kv - 1) * K->nb[1] + (Hkv - 1) * K->nb[2] + 256;
            const char *        ve = (const char *) V->data + (n_kv - 1) * V->nb[1] + (Hkv - 1) * V->nb[2] + 256;
            static const bool wide_ok = !getenv("GGML_SYCL_CHAIN_FA_WIDE") || atoi(getenv("GGML_SYCL_CHAIN_FA_WIDE"));
            A.wide = wide_ok && q8 && ke <= (const char *) kr->data + ggml_nbytes(kr) && ve <= (const char *) vr->data + ggml_nbytes(vr);
        }
        memcpy(&A.scale, (const float *) F->op_params, sizeof(float));
        P.fa_q8 = q8;
        P.kind  = 3;
        P.nwg   = (int) Hkv;
        if (!finish(chain, outs, P)) {
            return nope("fa plan");
        }
        if (A.n_blk > 1) {  // the partials: one buffer for all layers (a layer's merge kernel is done before the next attention)
            const size_t nb = (size_t) A.n_blk * H * FA_PART * sizeof(float) + 256;
            if (S.fa_part.second < nb) {
                size_t cap = 65536;
                while (cap < nb) {
                    cap *= 2;
                }
                S.fa_part = { (char *) sycl::malloc_device(cap, *S.upq), cap };  // the old one stays, see scratch()
            }
            A.part = (float *) S.fa_part.first;
        }
        fill.push_back([&A, Q, K, V, mask, sinks, table, ix, gate, y]() {
            A.q     = (const float *) Q->data;
            A.k     = (const char *) K->data;
            A.v     = (const char *) V->data;
            A.mask  = mask ? (const uint32_t *) mask->data : nullptr;
            A.table = (const float *) table->data;
            A.idx   = (const int32_t *) ix->data;
            A.sinks = sinks ? (const float *) sinks->data : nullptr;
            A.gate  = gate ? (const float *) gate->data : nullptr;
            A.dst   = (float *) y->data;
        });
        return true;
    }

    // a reordered q8_0 projection of a single column
    bool is_proj(const ggml_tensor * m, int64_t ncols) const {
        if (!node_is(m, GGML_OP_MUL_MAT) || S.role[idx(m)] != -1) {
            return false;
        }
        const ggml_tensor *           w  = m->src[0], * x = m->src[1];
        const ggml_tensor_extra_gpu * ex = (const ggml_tensor_extra_gpu *) w->extra;
        return leaf(w) && w->type == GGML_TYPE_Q8_0 && w->ne[0] == ncols && w->ne[2] == 1 && w->ne[3] == 1 && ex && ex->optimized_feature.reorder &&
               cont_f32(x) && ggml_nelements(x) == ncols && cont_f32(m) && ggml_nelements(m) == w->ne[1] && w->ne[1] < (1 << 24);
    }

    // The q8_0 projections of the same width that follow m0 and whose inputs exist when m0 runs (the K, V, Q,
    // relative and gate projections of a layer): one kernel at m0, the later ones write early into buffers of
    // their own.
    bool projections(const ggml_tensor * m0, ch_plan & P) {
        const int64_t ncols = m0->src[0] ? m0->src[0]->ne[0] : 0;
        if (ncols % 32 != 0 || ncols < 2048 || !is_proj(m0, ncols) || !ggml_sycl_q8_0_gemv_multi(nullptr, nullptr, 1, (int) ncols)) {
            return false;
        }
        std::vector<const ggml_tensor *> chain = { m0 };
        const int                        i0    = idx(m0);
        static const int window = getenv("GGML_SYCL_CHAIN_PROJ_WINDOW") ? atoi(getenv("GGML_SYCL_CHAIN_PROJ_WINDOW")) : 160;
        for (int k = i0 + 1; k < g->n_nodes && k < i0 + window && chain.size() < 6; ++k) {
            const ggml_tensor * m = g->nodes[k];
            if (is_view_or_noop(m)) {
                continue;
            }
            if (m->op == GGML_OP_MUL_MAT_ID) {
                break;  // the layer's attention is over
            }
            if (!is_proj(m, ncols)) {
                continue;
            }
            const ggml_tensor * r = root(m->src[1]);
            if (!leaf(r) && idx(r) >= i0) {
                continue;  // its input is made later
            }
            chain.push_back(m);
        }
        if (ch_debug() >= 3) {
            std::string d;
            for (const ggml_tensor * m : chain) {
                d += " " + std::to_string(idx(m)) + ":" + std::to_string(m->src[0]->ne[1]);
            }
            int others = 0;
            for (int k = i0 + 1; k < g->n_nodes && k < i0 + window; ++k) {
                const ggml_tensor * m = g->nodes[k];
                if (m->op == GGML_OP_MUL_MAT_ID) {
                    break;
                }
                if (m->op == GGML_OP_MUL_MAT && leaf(m->src[0]) && m->src[0]->ne[0] == ncols && m->src[0]->ne[1] > 100) {
                    others++;
                    const ggml_tensor_extra_gpu * ex = (const ggml_tensor_extra_gpu *) m->src[0]->extra;
                    d += std::string(" (") + std::to_string(k) + " " + ggml_type_name(m->src[0]->type) + (ex && ex->optimized_feature.reorder ? " r" : " -") +
                         (S.role[k] != -1 ? " taken" : "") + (!leaf(root(m->src[1])) && idx(root(m->src[1])) >= i0 ? " late" : "") + ")";
                }
            }
            fprintf(stderr, "ink-chain:   proj at %d:%s\n", i0, d.c_str());
        }
        if (chain.size() < 2) {
            return nope("proj alone");
        }
        P.kind     = 4;
        P.nwg      = 0;
        P.job_cols = (int) ncols;
        if (!finish(chain, chain, P, m0)) {
            return false;
        }
        P.jobs.resize(chain.size());
        auto & jobs = P.jobs;
        fill.push_back([&jobs, chain]() {
            for (size_t k = 0; k < chain.size(); ++k) {
                jobs[k] = { chain[k]->src[0]->data, (const float *) chain[k]->src[1]->data, (float *) chain[k]->data, (int) chain[k]->src[0]->ne[1] };
            }
        });
        return true;
    }

    // the MoE router at its SIGMOID s: MUL_MAT(W f32 [2304, 128], x) SIGMOID ADD(bias) ARGSORT GET_ROWS SUM_ROWS SCALE DIV SCALE
    bool router(const ggml_tensor * s0, ch_plan & P) {
        if (s0->op != GGML_OP_UNARY || ggml_get_unary_op(s0) != GGML_UNARY_OP_SIGMOID) {
            return false;
        }
        const int i0 = idx(s0);
        const ggml_tensor * n[8];
        int                 k = 0;
        for (int i = i0; i < g->n_nodes && k < 8; ++i) {
            if (!is_view_or_noop(g->nodes[i]) && (g->nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                n[k++] = g->nodes[i];
            }
        }
        if (k != 8 || n[1]->op != GGML_OP_ADD || n[2]->op != GGML_OP_ARGSORT || n[3]->op != GGML_OP_GET_ROWS || n[4]->op != GGML_OP_SUM_ROWS ||
            n[5]->op != GGML_OP_SCALE || n[6]->op != GGML_OP_DIV || n[7]->op != GGML_OP_SCALE) {
            return nope("router ops");
        }
        const ggml_tensor * lg   = n[0]->src[0];
        const ggml_tensor * bias = n[1]->src[1];
        const ggml_tensor * topk = n[3]->src[1];
        if (n[1]->src[0] != n[0] || n[2]->src[0] != n[1] || topk->view_src != n[2] || topk->view_offs != 0 || n[3]->src[0]->view_src != n[0] ||
            n[4]->src[0]->view_src != n[3] || n[5]->src[0] != n[4] || n[6]->src[0]->view_src != n[3] || n[6]->src[1] != n[5] ||
            n[7]->src[0]->view_src != n[6]) {
            return nope("router edges");
        }
        if (!node_is(lg, GGML_OP_MUL_MAT) || !cont_f32(lg) || lg->ne[0] != RT_E || lg->ne[1] != 1 || !leaf(lg->src[0]) ||
            !cont_f32(lg->src[0]) || lg->src[0]->ne[0] != RT_K || lg->src[0]->ne[1] != RT_E || !cont_f32(lg->src[1]) ||
            ggml_nelements(lg->src[1]) != RT_K || !leaf(bias) || !cont_f32(bias) || ggml_nelements(bias) != RT_E ||
            ggml_get_op_params_i32(n[2], 0) != GGML_SORT_ORDER_DESC || topk->ne[0] != 8 || !cont_f32(n[7]) || ggml_nelements(n[7]) != 8 ||
            f_param(n[5], 0) != 1.0f || f_param(n[7], 1) != 0.0f || n[2]->type != GGML_TYPE_I32) {
            return nope("router shape");
        }
        std::vector<const ggml_tensor *> chain = { lg }, outs = { n[2], n[7] };
        for (int j = 0; j < 8; ++j) {
            chain.push_back(n[j]);
        }
        for (const ggml_tensor * t : { lg, n[0], n[1], n[3], n[4], n[5], n[6] }) {
            if (used_outside(t, chain)) {
                return nope("router used");
            }
        }
        P.kind = 6;
        P.nwg  = RT_WG;
        if (!finish(chain, outs, P)) {
            return false;
        }
        static uint32_t * counter = nullptr;
        if (!counter) {
            counter = sycl::malloc_device<uint32_t>(16, *S.upq);
            S.upq->memset(counter, 0, 64).wait();
        }
        rt_par & T = P.rtp;
        T.logits   = (float *) scratch(RT_E * 4 + 256);
        T.counter  = counter;
        T.eps      = f_param(n[5], 1);
        T.wsc      = f_param(n[7], 0);
        T.nu       = 8;
        const ggml_tensor * W = lg->src[0], * x = lg->src[1], * ids = n[2], * wt = n[7];
        fill.push_back([&T, W, x, bias, ids, wt]() {
            T.W    = (const float *) W->data;
            T.x    = (const float *) x->data;
            T.bias = (const float *) bias->data;
            T.ids  = (int32_t *) ids->data;
            T.wts  = (float *) wt->data;
        });
        return true;
    }

    // The loop controls that start at CONCAT node c0 and the ones after it in the same layer whose inputs exist by
    // then (the Q, K and V inputs of a looped layer), each with the norm that follows: three kernels for all.
    bool controls(const ggml_tensor * c0, ch_plan & P) {
        struct inst {
            int                 ix[11];
            const ggml_tensor * t[7];
            const ggml_tensor * n2 = nullptr, * fm = nullptr, * nw = nullptr;
        };
        std::vector<inst> v;
        const int         i0 = idx(c0);
        auto take = [&](int i, inst & I) {
            if (!ggml_sycl_ink_control_match(g, i, I.ix, I.t)) {
                return false;
            }
            for (int k = 0; k < 11; ++k) {
                if (S.role[I.ix[k]] != -1) {
                    return false;
                }
            }
            // the norm: RMS_NORM MUL(w) as the only reader
            const ggml_tensor * rn = single_user(I.t[6]);
            const ggml_tensor * fm = rn && rn->op == GGML_OP_RMS_NORM && cont_f32(rn) && ggml_nelements(rn) == ggml_nelements(I.t[6]) &&
                                             S.role[idx(rn)] == -1 ? single_user(rn) : nullptr;
            if (fm && fm->op == GGML_OP_MUL && cont_f32(fm) && S.role[idx(fm)] == -1 && !(I.t[6]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                const ggml_tensor * w = root(fm->src[0]) == rn ? fm->src[1] : fm->src[0];
                if (leaf(w) && cont_f32(w) && ggml_nelements(w) == ggml_nelements(rn)) {
                    I.n2 = rn;
                    I.fm = fm;
                    I.nw = w;
                }
            }
            return true;
        };
        inst I0;
        if (!take(i0, I0)) {
            return false;
        }
        v.push_back(I0);
        const int64_t E = ggml_nelements(I0.t[0]), R = I0.t[2]->ne[1];
        const int     run = I0.fm ? idx(I0.fm) : I0.ix[10];
        for (int k = I0.ix[10] + 1; k < g->n_nodes && k < i0 + 400 && v.size() < 4; ++k) {
            const ggml_tensor * n = g->nodes[k];
            if (n->op == GGML_OP_FLASH_ATTN_EXT || n->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            inst I;
            if (n->op != GGML_OP_CONCAT || idx(n) < 0 || !take(k, I) || ggml_nelements(I.t[0]) != E || I.t[2]->ne[1] != R ||
                (I.fm != nullptr) != (I0.fm != nullptr)) {
                continue;
            }
            bool ready = true;
            for (int j = 0; j < 2; ++j) {  // cur and msg were made before this chain runs
                const ggml_tensor * r = root(I.t[j]);
                const int           ri = idx(r);
                ready = ready && (leaf(r) || (ri >= 0 && (S.owner[ri] >= 0 ? S.plans[S.owner[ri]].last < run : ri < run)));
            }
            if (ready) {
                v.push_back(I);
            }
        }
        static const int min_ctl = getenv("GGML_SYCL_CHAIN_CTL_MIN") ? atoi(getenv("GGML_SYCL_CHAIN_CTL_MIN")) : 1;
        if ((int) v.size() < min_ctl) {
            return nope("control alone");
        }
        if (E != CT_E || R != CT_R) {
            return nope("control size");
        }
        std::vector<const ggml_tensor *> chain, outs;
        for (const inst & I : v) {
            for (int k = 0; k < 11; ++k) {
                chain.push_back(g->nodes[I.ix[k]]);
            }
            if (I.fm) {
                chain.push_back(I.n2);
                chain.push_back(I.fm);
            }
            outs.push_back(I.fm ? I.fm : I.t[6]);
        }
        P.kind  = 5;
        P.nwg   = 0;
        P.ctl_E = (int) E;
        P.ctl_R = (int) R;
        if (!finish(chain, outs, P, g->nodes[run])) {
            return false;
        }
        P.ctl.resize(v.size());
        for (size_t k = 0; k < v.size(); ++k) {
            ggml_sycl_ink_control & C = P.ctl[k];
            C.g    = (float *) scratch((size_t) R * 8 + 256);
            C.out  = v[k].fm ? (float *) scratch((size_t) E * 4 + 256) : nullptr;
            C.eps  = f_param(v[k].t[5], 0);
            C.neps = v[k].n2 ? f_param(v[k].n2, 0) : 0.0f;
            const inst I = v[k];
            fill.push_back([&C, I]() {
                C.cur = (const float *) I.t[0]->data;
                C.msg = (const float *) I.t[1]->data;
                C.wd  = (const float *) I.t[2]->data;
                C.wf  = (const float *) I.t[3]->data;
                C.wg  = (const float *) I.t[4]->data;
                if (I.fm) {
                    C.nw  = (const float *) I.nw->data;
                    C.dst = (float *) I.fm->data;
                } else {
                    C.out = (float *) I.t[6]->data;
                }
            });
        }
        ch_plan * pp = &P;
        fill.push_back([pp]() {
            ctl_par & T = pp->ctlp;
            T.n         = (int) pp->ctl.size();
            for (int k = 0; k < T.n; ++k) {
                const ggml_sycl_ink_control & C = pp->ctl[k];
                T.cur[k] = C.cur; T.msg[k] = C.msg; T.wd[k] = C.wd; T.wf[k] = C.wf; T.wg[k] = C.wg; T.nw[k] = C.nw;
                T.part[k] = C.g; T.out[k] = C.out; T.dst[k] = C.dst; T.eps[k] = C.eps; T.neps[k] = C.neps;
            }
        });
        return true;
    }
};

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

void run(ggml_backend_sycl_context & ctx, const ggml_cgraph * g, const ch_plan & P,
         bool (*compute)(ggml_backend_sycl_context &, ggml_tensor *)) {
    dpct::queue_ptr q = ctx.stream();
    for (int k : P.pre) {
        compute(ctx, g->nodes[k]);
    }
    // GGML_SYCL_CHAIN_PROF=1 (direct mode): ticks between the stamps of the kernel, see CH_STAMP
    static const bool prof = getenv("GGML_SYCL_CHAIN_PROF") && atoi(getenv("GGML_SYCL_CHAIN_PROF"));
    if (P.kind == 1 && prof) {
        static uint64_t * dev = nullptr;
        static double     acc[96];
        static long       n = 0;
        if (!dev) {
            dev = sycl::malloc_device<uint64_t>(64, *g_ch.upq);
        }
        attn_prep_kernel_t<true> kp{ P.attn.K, P.attn.V, P.attn.Q, P.attn.R, dev };
        q->wait();
        q->parallel_for(sycl::nd_range<1>((size_t) P.nwg * CH_W, CH_W), kp).wait();
        uint64_t h[64];
        q->memcpy(h, dev, sizeof(h)).wait();
        static const int seq[][2] = { { 0, 1 }, { 1, 2 }, { 2, 3 }, { 0, 3 }, { 48, 49 }, { 0, 49 }, { 16, 17 }, { 17, 18 }, { 18, 19 }, { 16, 19 },
                                      { 32, 33 }, { 0, 19 }, { 0, 33 } };
        const int        ns = sizeof(seq) / sizeof(seq[0]);
        for (int k = 0; k < ns; ++k) {
            acc[k] += (double) (int64_t) (h[seq[k][1]] - h[seq[k][0]]);
        }
        if (++n % 400 == 0) {
            fprintf(stderr, "ink-chain prof (us, %ld kernels):", n);
            for (int k = 0; k < ns; ++k) {
                fprintf(stderr, " %d-%d %.2f", seq[k][0], seq[k][1], acc[k] / 400 / 2260.0);
                acc[k] = 0;
            }
            fprintf(stderr, "\n");
        }
        return;
    }
    if (P.kind == 2 && prof) {
        static uint64_t * dev = nullptr;
        static double     acc[8];
        static long       n = 0;
        if (!dev) {
            dev = sycl::malloc_device<uint64_t>(64, *g_ch.upq);
        }
        q->wait();
        const sycl::nd_range<1> r((size_t) P.mixp.nt, (size_t) P.mixp.nt);
        if (P.mixp.nq == 1) {
            q->parallel_for(r, mix_kernel_t<true, 1>{ P.mixp, dev }).wait();
        } else {
            q->parallel_for(r, mix_kernel_t<true, 4>{ P.mixp, dev }).wait();
        }
        uint64_t h[8];
        q->memcpy(h, dev, sizeof(h)).wait();
        for (int k = 0; k < 5; ++k) {
            acc[k] += (double) (int64_t) (h[k + 1] - h[k]);
        }
        if (++n % 800 == 0) {
            fprintf(stderr, "ink-chain prof mix (us, %ld kernels):", n);
            for (int k = 0; k < 5; ++k) {
                fprintf(stderr, " %d-%d %.2f", k, k + 1, acc[k] / 800 / 2260.0);
                acc[k] = 0;
            }
            fprintf(stderr, "\n");
        }
        return;
    }
    if (P.kind == 4) {
        ggml_sycl_q8_0_gemv_multi(q, P.jobs.data(), (int) P.jobs.size(), P.job_cols);
        return;
    }
    if (P.kind == 6) {
        static const int rdbg = getenv("GGML_SYCL_RT_DBG") ? atoi(getenv("GGML_SYCL_RT_DBG")) : 0;
        rt_par           rp   = P.rtp;
        rp.dbg                = rdbg;
        q->parallel_for(sycl::nd_range<1>((size_t) RT_WG * 8, 8), router_kernel{ rp });
        static const bool dbg = getenv("GGML_SYCL_RT_DEBUG") != nullptr;
        static int        nd  = 0;
        if (dbg && nd++ < 3) {
            const rt_par &     T = P.rtp;
            std::vector<float> W(RT_K * RT_E), x(RT_K), lg(RT_E), wt(8), b(RT_E);
            std::vector<int>   id(8);
            uint32_t           cnt = 0;
            q->wait();
            q->memcpy(W.data(), T.W, W.size() * 4).wait();
            q->memcpy(x.data(), T.x, x.size() * 4).wait();
            q->memcpy(lg.data(), T.logits, lg.size() * 4).wait();
            q->memcpy(b.data(), T.bias, b.size() * 4).wait();
            q->memcpy(wt.data(), T.wts, 32).wait();
            q->memcpy(id.data(), T.ids, 32).wait();
            q->memcpy(&cnt, T.counter, 4).wait();
            double worst = 0;
            for (int r = 0; r < RT_E; ++r) {
                double a = 0;
                for (int k = 0; k < RT_K; ++k) a += (double) W[r * RT_K + k] * x[k];
                worst = std::max(worst, std::fabs(a - lg[r]));
            }
            fprintf(stderr, "rt dbg: logits worst %g, counter %u, ids %d %d %d %d %d %d %d %d, w %g %g %g %g, eps %g wsc %g\n", worst, cnt, id[0], id[1],
                    id[2], id[3], id[4], id[5], id[6], id[7], wt[0], wt[1], wt[2], wt[3], T.eps, T.wsc);
        }
        return;
    }
    if (P.kind == 5) {
        static const int old = getenv("GGML_SYCL_CHAIN_CTL_OLD") ? atoi(getenv("GGML_SYCL_CHAIN_CTL_OLD")) : 0;
        static const int nd  = getenv("GGML_SYCL_CHAIN_CTL_ND") ? atoi(getenv("GGML_SYCL_CHAIN_CTL_ND")) : 8;
        if (old) {
            ggml_sycl_ink_control_multi(*q, P.ctl.data(), (int) P.ctl.size(), P.ctl_E, P.ctl_R);
            return;
        }
        const size_t n = (size_t) P.ctlp.n;
        q->parallel_for(sycl::nd_range<1>(n * CT_R * CT_S, CT_S), ctl_down_kernel{ P.ctlp });
        if (nd == 4) {
            q->parallel_for(sycl::nd_range<1>(n * (CT_E / 4), 8), ctl_out_kernel<4>{ P.ctlp });
        } else {
            q->parallel_for(sycl::nd_range<1>(n * (CT_E / 8), 8), ctl_out_kernel<8>{ P.ctlp });
        }
        if (P.ctlp.nw[0] != nullptr) {
            q->parallel_for(sycl::nd_range<1>(n * ctl_norm_kernel::NT, ctl_norm_kernel::NT), ctl_norm_kernel{ P.ctlp });
        }
        return;
    }
    if (P.kind == 3) {
        const sycl::nd_range<2> r(sycl::range<2>((size_t) P.fap.n_blk, (size_t) P.fap.Hkv * FA_T), sycl::range<2>(1, FA_T));
        if (prof) {
            static uint64_t * dev = nullptr;
            static long       n   = 0;
            if (!dev) {
                dev = sycl::malloc_device<uint64_t>(64, *g_ch.upq);
            }
            q->wait();
            if (P.fa_q8) {
                q->parallel_for(r, fa_kernel_t<true, true>{ P.fap, dev }).wait();
            } else {
                q->parallel_for(r, fa_kernel_t<true, false>{ P.fap, dev }).wait();
            }
            uint64_t h[16];
            q->memcpy(h, dev, sizeof(h)).wait();
            static const int sq[][2] = { { 0, 8 }, { 8, 9 }, { 9, 10 }, { 10, 1 }, { 1, 2 }, { 2, 6 }, { 6, 7 }, { 0, 7 } };
            static double    ac2[8];
            for (int k = 0; k < 8; ++k) {
                ac2[k] += (double) (int64_t) (h[sq[k][1]] - h[sq[k][0]]);
            }
            if (++n % 400 == 0) {
                fprintf(stderr, "ink-chain prof attention (us, %ld kernels):", n);
                for (int k = 0; k < 8; ++k) {
                    fprintf(stderr, " %d-%d %.2f", sq[k][0], sq[k][1], ac2[k] / 400 / 2260.0);
                    ac2[k] = 0;
                }
                fprintf(stderr, "\n");
            }
        } else if (P.fa_q8) {
            q->parallel_for(r, fa_kernel_t<false, true>{ P.fap, nullptr });
        } else {
            q->parallel_for(r, fa_kernel_t<false, false>{ P.fap, nullptr });
        }
        if (P.fap.n_blk > 1) {
            q->parallel_for(sycl::nd_range<1>((size_t) 3 * P.fap.Hkv * 8, 8), fa_merge_kernel{ P.fap });
        }
    } else if (P.kind == 1) {
        q->parallel_for(sycl::nd_range<1>((size_t) P.nwg * CH_W, CH_W), P.attn);
    } else if (P.kind == 2) {
        const sycl::nd_range<1> r((size_t) P.mixp.nt, (size_t) P.mixp.nt);
        if (P.mixp.nq == 1) {
            q->parallel_for(r, mix_kernel_t<false, 1>{ P.mixp, nullptr });
        } else {
            q->parallel_for(r, mix_kernel_t<false, 4>{ P.mixp, nullptr });
        }
    }
}

// the bytes of an output of a chain (the row of a SET_ROWS)
struct ch_region {
    const ggml_tensor * t;
    char *              base;
    size_t              nb;
    std::vector<char>   before, a, b;
};

void check(ggml_backend_sycl_context & ctx, const ggml_cgraph * g, const ch_plan & P,
           bool (*compute)(ggml_backend_sycl_context &, ggml_tensor *)) {
    ch_state &      S = g_ch;
    dpct::queue_ptr q = ctx.stream();
    q->wait();
    std::vector<ch_region> rs;
    for (int o : P.outs) {
        ch_region r;
        r.t    = g->nodes[o];
        r.base = (char *) r.t->data;
        r.nb   = ggml_nbytes(r.t);
        if (r.t->op == GGML_OP_SET_ROWS && r.t->src[1]->type == GGML_TYPE_I32) {
            const ch_range rr = rng(r.t);  // a conv state store into rollback slots: slot 0
            r.nb              = rr.hi - rr.lo;
        } else if (r.t->op == GGML_OP_SET_ROWS) {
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
    // what the reference run may overwrite with the intermediates it computes late: the inputs of the chain
    // (restored before each reader) and the outputs of the other nodes of the span (restored at the end)
    struct saved {
        const ggml_tensor * t;
        int                 reader;
        std::vector<char>   v;
    };
    std::vector<saved> sv;
    for (const auto & e : P.ext) {
        if (leaf(root(e.first))) {
            continue;  // weights and graph inputs: no intermediate lands on them, and a mat-vec may reorder its weights
        }
        sv.push_back({ e.first, e.second, {} });
    }
    for (int k : P.between) {
        sv.push_back({ g->nodes[k], -1, {} });
    }
    for (saved & s : sv) {
        s.v.resize(ggml_nbytes(s.t));
        q->memcpy(s.v.data(), s.t->data, s.v.size()).wait();
    }
    run(ctx, g, P, compute);
    q->wait();
    for (ch_region & r : rs) {
        q->memcpy(r.a.data(), r.base, r.nb).wait();
        q->memcpy(r.base, r.before.data(), r.nb).wait();
    }
    for (int k : P.nodes) {
        for (saved & s : sv) {
            if (s.reader == k) {
                q->memcpy(s.t->data, s.v.data(), s.v.size()).wait();
            }
        }
        compute(ctx, g->nodes[k]);
        q->wait();
        for (ch_region & r : rs) {  // right away: a later node of the chain may reuse the buffer
            if (r.t == g->nodes[k]) {
                q->memcpy(r.b.data(), r.base, r.nb).wait();
            }
        }
    }
    S.n_checked++;
    bool bad = false;
    for (ch_region & r : rs) {
        const ggml_tensor * out = r.t;
        double              worst = 0;
        size_t              wi = 0, cnt = 0;
        float               va_w = 0, vb_w = 0;
        if (out->type == GGML_TYPE_F32) {
            const float * fa = (const float *) r.a.data();
            const float * fb = (const float *) r.b.data();
            {  // the size of the differences that pass: rms of the difference over rms of the reference
                double sd = 0, sr = 0;
                for (size_t e = 0; e < r.nb / 4; ++e) {
                    sd += ((double) fa[e] - fb[e]) * ((double) fa[e] - fb[e]);
                    sr += (double) fb[e] * fb[e];
                }
                static std::map<std::string, std::pair<double, long>> acc;
                auto & a2 = acc[std::string("kind ") + std::to_string(P.kind) + " " + ggml_op_desc(out)];
                a2.first  = std::max(a2.first, std::sqrt(sd / std::max(sr, 1e-30)));
                a2.second++;
                if (S.n_checked % 200 == 199 && &r == &rs.back()) {
                    for (auto & kv : acc) {
                        fprintf(stderr, "ink-chain check: %-20s worst rms difference %.2e of the reference (%ld outputs)\n", kv.first.c_str(),
                                kv.second.first, kv.second.second);
                    }
                }
            }
            for (size_t e = 0; e < r.nb / 4; ++e) {
                const double d = std::fabs((double) fa[e] - fb[e]) / std::max(1.0, (double) std::fabs(fb[e]));
                if (!(d <= 2e-4)) {
                    cnt++;
                    if (!(d <= worst)) {
                        worst = std::isfinite(d) ? d : 1e30;
                        wi    = e;
                        va_w  = fa[e];
                        vb_w  = fb[e];
                    }
                }
            }
        } else if (out->type == GGML_TYPE_Q8_0) {
            for (size_t blk = 0; blk < r.nb / 34; ++blk) {  // f16 scale, 32 int8: the dequantized values
                const char * pa = r.a.data() + 34 * blk;
                const char * pb = r.b.data() + 34 * blk;
                ggml_fp16_t  ha, hb;
                memcpy(&ha, pa, 2);
                memcpy(&hb, pb, 2);
                const float da = GGML_FP16_TO_FP32(ha), db = GGML_FP16_TO_FP32(hb);
                for (int j = 0; j < 32; ++j) {
                    const double va = da * (int8_t) pa[2 + j], vb = db * (int8_t) pb[2 + j];
                    if (!(std::fabs(va - vb) <= 1.01 * db + 1e-6)) {
                        cnt++;
                        if (!(std::fabs(va - vb) <= worst)) {
                            worst = std::fabs(va - vb);
                            wi    = 32 * blk + j;
                            va_w  = (float) va;
                            vb_w  = (float) vb;
                        }
                    }
                }
            }
        } else if (out->type == GGML_TYPE_F16) {
            const ggml_fp16_t * ha = (const ggml_fp16_t *) r.a.data();
            const ggml_fp16_t * hb = (const ggml_fp16_t *) r.b.data();
            for (size_t e = 0; e < r.nb / 2; ++e) {
                const double va = GGML_FP16_TO_FP32(ha[e]), vb = GGML_FP16_TO_FP32(hb[e]);
                const double d  = std::fabs(va - vb) / std::max(1.0, std::fabs(vb));
                if (!(d <= 2e-3)) {
                    cnt++;
                    if (!(d <= worst)) {
                        worst = std::isfinite(d) ? d : 1e30;
                        wi    = e;
                        va_w  = (float) va;
                        vb_w  = (float) vb;
                    }
                }
            }
        } else if (P.kind == 6 && out->op == GGML_OP_ARGSORT) {
            cnt = memcmp(r.a.data(), r.b.data(), std::min<size_t>(r.nb, 4 * 8)) != 0;  // the router uses the first 8
        } else {
            cnt = memcmp(r.a.data(), r.b.data(), r.nb) != 0;
        }
        if (cnt && out->type == GGML_TYPE_F32 && ch_debug() >= 2) {
            const float * fa = (const float *) r.a.data();
            const float * fb = (const float *) r.b.data();
            const float * f0 = (const float *) r.before.data();
            int           shown = 0;
            for (size_t e = 0; e < r.nb / 4 && shown < 10; ++e) {
                if (!(std::fabs((double) fa[e] - fb[e]) / std::max(1.0, (double) std::fabs(fb[e])) <= 2e-4)) {
                    fprintf(stderr, "ink-chain check:   [%zu] chain %g ref %g before %g\n", e, fa[e], fb[e], f0[e]);
                    shown++;
                }
            }
            fprintf(stderr, "ink-chain check:   span %d..%d, %zu nodes, %zu between, outs", P.first, P.last, P.nodes.size(), P.between.size());
            for (int o : P.outs) {
                fprintf(stderr, " %d:%s@%p+%zu", o, ggml_op_desc(g->nodes[o]), g->nodes[o]->data, ggml_nbytes(g->nodes[o]));
            }
            fprintf(stderr, "\n");
            for (const auto & e : P.ext) {
                fprintf(stderr, "ink-chain check:   ext of %d %s: %s %s @%p+%zu\n", e.second, ggml_op_desc(g->nodes[e.second]),
                        ggml_op_desc(root(e.first)), root(e.first)->name, e.first->data, ggml_nbytes(e.first));
            }
        }
        if (cnt) {
            fprintf(stderr, "ink-chain check: kind %d %s %s %s [%lld,%lld]: %zu differ, worst at %zu: chain %g ref %g\n", P.kind,
                    ggml_op_desc(out), ggml_type_name(out->type), out->name, (long long) out->ne[0], (long long) out->ne[1], cnt, wi,
                    va_w, vb_w);
        }
        bad = bad || cnt != 0;
    }
    S.n_bad += bad;
    for (saved & s : sv) {
        q->memcpy(s.t->data, s.v.data(), s.v.size()).wait();
    }
    for (ch_region & r : rs) {  // an input may be the place of an output (a conv state read in place)
        q->memcpy(r.base, r.b.data(), r.nb).wait();
    }
    if (S.n_checked % 200 == 0) {
        fprintf(stderr, "ink-chain check: %ld chains checked, %ld differ\n", S.n_checked, S.n_bad);
    }
}

}  // namespace

void ggml_sycl_chain_prepare(ggml_backend_sycl_context & ctx, const ggml_cgraph * g, bool vm_active) {
    struct timer {  // GGML_SYCL_CHAIN_DEBUG: the host time of the planning
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        int                                   n_nodes;
        ~timer() {
            static double total = 0;
            static long   calls = 0;
            const double  ms    = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            total += ms;
            calls++;
            if (ch_debug() && (ms > 5.0 || calls % 500 == 0)) {
                fprintf(stderr, "ink-chain: planning %d nodes took %.1f ms (%ld calls, %.1f ms in all)\n", n_nodes, ms, calls, total);
            }
        }
    } tm;
    tm.n_nodes   = g->n_nodes;
    ch_state & S = g_ch;
    S.active     = false;
    S.planned    = nullptr;
    S.plans.clear();
    if (!ch_mask() || vm_active || !decode_graph(g)) {
        return;
    }
    dpct::queue_ptr q = ctx.stream();
    if (!S.upq) {
        S.upq = new sycl::queue(q->get_context(), q->get_device(), sycl::property::queue::in_order{});
    }
    S.role.assign(g->n_nodes, -1);
    S.owner.assign(g->n_nodes, -1);
    S.n_scratch = 0;
    S.n_reloc   = 0;
    ch_planner P{ g, S, {}, {}, {}, {} };
    for (int i = 0; i < g->n_nodes; ++i) {
        ggml_tensor * n = g->nodes[i];
        if (!is_view_or_noop(n) && (n->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            P.index[n] = i;
        }
        if (n->view_src) {
            P.views[n->view_src].push_back(n);
        }
        if (!is_view_or_noop(n)) {
            for (int s2 = 0; s2 < GGML_MAX_SRC && n->src[s2]; ++s2) {
                std::vector<int> & u = P.users[root(n->src[s2])];
                if (u.empty() || u.back() != i) {
                    u.push_back(i);
                }
            }
        }
    }
    for (int i = 0; i < g->n_leafs; ++i) {
        if (g->leafs[i]->view_src) {
            P.views[g->leafs[i]->view_src].push_back(g->leafs[i]);
        }
    }
    // An NVFP4 expert down projection may compute the SITU of the gate_up output itself (ink-fuse.cpp, deferred SITU):
    // then its result must not lie over that output. Moved here, before any chain takes the pointers.
    for (int i = 0; (ch_mask() & 512) && i < g->n_nodes; ++i) {
        ggml_tensor * n = g->nodes[i];
        if (n->op != GGML_OP_MUL_MAT_ID || P.idx(n) < 0 || n->src[0]->type != GGML_TYPE_NVFP4) {
            continue;
        }
        for (int k = i - 1; k >= 0 && k > i - 24; --k) {
            const ggml_tensor * p = g->nodes[k];
            if (p->op == GGML_OP_MUL_MAT_ID) {
                const ch_range a = rng(n), b = rng(p);
                if (a.lo < b.hi && b.lo < a.hi) {
                    P.relocate(n);
                }
                break;
            }
        }
    }
    std::map<int, int> n_kind;
    for (int i = 0; i < g->n_nodes; ++i) {
        const ggml_tensor * n = g->nodes[i];
        if (P.idx(n) < 0) {
            continue;
        }
        // at a flash attention: what prepares it, then the attention itself
        const int kinds[2] = { n->op == GGML_OP_FLASH_ATTN_EXT ? 1 : n->op == GGML_OP_SOFT_MAX ? 2 : n->op == GGML_OP_MUL_MAT ? 4 :
                               n->op == GGML_OP_CONCAT ? 5 : n->op == GGML_OP_UNARY && ggml_get_unary_op(n) == GGML_UNARY_OP_SIGMOID ? 6 : 0,
                               n->op == GGML_OP_FLASH_ATTN_EXT ? 3 : 0 };
        for (int kind : kinds) {
            if (!kind || !(ch_mask() & (1 << (kind - 1)))) {
                continue;
            }
            if (S.role[i] != -1 && kind != 1 && kind != 3) {
                continue;  // already in a chain
            }
            const size_t f0 = P.fill.size();
            S.plans.emplace_back();
            ch_plan & pl = S.plans.back();
            if (kind == 1 ? P.attn_prep(n, pl) : kind == 2 ? P.mix(n, pl) : kind == 3 ? P.attn(n, pl) : kind == 4 ? P.projections(n, pl) :
                                                                                                          kind == 6 ? P.router(n, pl) : P.controls(n, pl)) {
                for (int k : pl.nodes) {
                    S.role[k]  = -2;
                    S.owner[k] = (int) S.plans.size() - 1;
                }
                S.role[pl.last] = (int) S.plans.size() - 1;
                n_kind[kind]++;
            } else {
                S.plans.pop_back();
                P.fill.resize(f0);
            }
        }
    }
    // The copy of the conv state of a layer (GET_ROWS of the one row of a sequence) is not needed when every reader
    // is a chain: each convolution reads its channels of the state before it stores them, so the readers get the
    // state itself. GGML_SYCL_CHAIN bit 256.
    int n_elided = 0;
    for (int i = 0; (ch_mask() & 256) && i < g->n_nodes; ++i) {
        ggml_tensor * n = g->nodes[i];
        if (n->op != GGML_OP_GET_ROWS || P.idx(n) < 0 || S.role[i] != -1 || n->view_src || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            continue;
        }
        const ggml_tensor * st = n->src[0];
        if (!leaf(root(st)) || st->type != GGML_TYPE_F32 || st->ne[1] != 1 || st->ne[2] != 1 || !ggml_is_contiguous(st) || n->type != GGML_TYPE_F32 ||
            ggml_nelements(n) != st->ne[0] || !n->src[1] || ggml_nelements(n->src[1]) != 1) {
            if (ch_debug() >= 3) {
                fprintf(stderr, "ink-chain:   state copy at %d: src %s [%lld,%lld,%lld] leaf %d, out %lld\n", i, ggml_type_name(st->type),
                        (long long) st->ne[0], (long long) st->ne[1], (long long) st->ne[2], (int) leaf(root(st)), (long long) ggml_nelements(n));
            }
            continue;
        }
        int  owner = -1;
        bool ok    = true;
        for (int k : P.users_of(n)) {
            const ggml_tensor * u = g->nodes[k];
            for (int s2 = 0; s2 < GGML_MAX_SRC && u->src[s2]; ++s2) {
                if (root(u->src[s2]) == n) {
                    // a CONCAT of a chain's convolution, run where the state rows are still the old ones
                    const bool uok = u->op == GGML_OP_CONCAT && S.owner[k] >= 0 && (S.plans[S.owner[k]].kind == 1 || S.plans[S.owner[k]].kind == 2);
                    if (!uok && ch_debug() >= 3) {
                        fprintf(stderr, "ink-chain:   state copy at %d: user %d %s %s owner %d\n", i, k, ggml_op_desc(u), u->name, S.owner[k]);
                    }
                    ok    = ok && uok;
                    owner = S.owner[k];
                }
            }
        }
        if (!ok || owner < 0) {
            continue;
        }
        const ptrdiff_t delta = (const char *) st->data - (const char *) n->data;
        auto            move  = [&](ggml_tensor * t) {
            if (t == n || t->view_src == n) {
                S.undo.push_back({ t, t->data });
                t->data = (char *) t->data + delta;
            }
        };
        move(n);
        auto vi = P.views.find(n);
        if (vi != P.views.end()) {
            for (ggml_tensor * v : vi->second) {
                move(v);
            }
        }
        S.role[i]  = -2;
        S.owner[i] = owner;
        n_elided++;
    }
    for (auto & f : P.fill) {  // the pointers, now that no output moves any more (relocate)
        f();
    }
    S.active  = !S.plans.empty();
    S.planned = g;
    if (ch_debug()) {
        static int printed = 0;
        if (printed++ < 4) {
            fprintf(stderr, "ink-chain: %zu chains (attention prep %d, mix %d, attention %d, projections %d, controls %d, router %d) in %d nodes, %d outputs moved, %d state copies dropped\n",
                    S.plans.size(), n_kind[1], n_kind[2], n_kind[3], n_kind[4], n_kind[5], n_kind[6], g->n_nodes, S.n_reloc, n_elided);
            for (auto & w : P.why) {
                fprintf(stderr, "ink-chain:   no match: %-28s %d\n", w.first.c_str(), w.second);
            }
            if (!S.plans.empty() && ch_debug() >= 2) {
                const ch_plan & p = S.plans[S.plans.size() / 2];
                fprintf(stderr, "ink-chain:   e.g. nodes %d..%d: %zu chain nodes, %zu others, %d work-groups\n", p.first, p.last,
                        p.nodes.size(), p.between.size(), p.nwg);
            }
        }
    }
}

void ggml_sycl_chain_finish() {
    ch_state & S = g_ch;
    for (auto it = S.undo.rbegin(); it != S.undo.rend(); ++it) {
        it->first->data = it->second;
    }
    S.undo.clear();
    S.active  = false;
    S.planned = nullptr;
}

int ggml_sycl_chain_role(const ggml_cgraph * g, int i) {
    const ch_state & S = g_ch;
    if (!S.active || S.planned != g || i >= (int) S.role.size()) {
        return 0;
    }
    return S.role[i] == -1 ? 0 : S.role[i] == -2 ? 1 : 2;
}

const char * ggml_sycl_chain_label(int i) {
    static const char * names[] = { "CHAIN", "CHAIN attention prep", "CHAIN mix", "CHAIN attention", "CHAIN projections", "CHAIN controls", "CHAIN router" };
    const ch_state &    S       = g_ch;
    const int           k       = S.plans[S.role[i]].kind;
    return k == 2 && S.plans[S.role[i]].mixp.nq > 1 ? "CHAIN mix (queries)" : names[k >= 0 && k <= 6 ? k : 0];
}

void ggml_sycl_chain_run(ggml_backend_sycl_context & ctx, const ggml_cgraph * g, int i,
                         bool (*compute)(ggml_backend_sycl_context &, ggml_tensor *)) {
    const ch_state & S = g_ch;
    const ch_plan &  P = S.plans[S.role[i]];
    if (ch_check()) {
        check(ctx, g, P, compute);
        return;
    }
    run(ctx, g, P, compute);
}
