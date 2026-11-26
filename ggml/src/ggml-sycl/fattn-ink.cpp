// [a770] Flash attention with an indexed per-query, per-head bias (Inkling 2 relative-position bias), sinks,
// GQA and F16 / Q8_0 K/V caches. ggml's reference: ggml_compute_forward_flash_attn_ext_f16_one_chunk().
//
//   score(q, k) = scale*dot(Q[q,h], K[k,h/G]) + mask[q, k] + table[idx[k, q], h, q]
//
// One sub-group of 16 lanes handles one query and the G query heads of one KV head. Each lane owns 8 of the 128
// dims; 16 keys at a time are dotted, then reduce-scattered so lane j holds the score of key j. Long KV ranges are
// split into chunks (flash-decoding) and merged by a second kernel.

#include "fattn-ink.hpp"
#include "common.hpp"

#include <cmath>

namespace {

constexpr int INK_SG = 16;
constexpr int INK_D  = 128;
constexpr int INK_DL = INK_D / INK_SG;  // dims per lane

struct ink_params {
    const char *    q;
    const char *    k;
    const char *    v;
    const sycl::half * mask;
    const float *   sinks;
    const float *   table;
    const int32_t * idx;
    float *         dst;
    float *         part;  // [n_chunks][n_q_tot][H][2 + D] when split

    int64_t n_kv, n_q, n_stream, H, Hkv, n_bins;
    int64_t nbq1, nbq2, nbq3;
    int64_t nbk1, nbk2, nbk3;
    int64_t nbv1, nbv2, nbv3;
    int64_t mask_nb1, mask_nb3, mask_ne3;  // in halves
    int64_t idx_nb1;                       // in int32
    int64_t dst_nb1;                       // in floats (one row = one head of one query)
    int64_t chunk;                         // keys per chunk
    int     n_chunks;
    float   scale;
};

// 8 dims of one K/V row as floats
template <ggml_type T> struct ink_row;

template <> struct ink_row<GGML_TYPE_F16> {
    static inline void load(const char * row, int lane, float * out) {
        const sycl::vec<sycl::half, 8> h = *(const sycl::vec<sycl::half, 8> *) (row + lane * 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = (float) h[i];
        }
    }
};

template <> struct ink_row<GGML_TYPE_Q8_0> {
    static inline void load(const char * row, int lane, float * out) {
        const block_q8_0 * b  = (const block_q8_0 *) row + (lane >> 2);
        const float        d  = (float) b->d;
        const sycl::vec<int8_t, 8> qv = *(const sycl::vec<int8_t, 8> *) (b->qs + (lane & 3) * 8);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = d * (float) qv[i];
        }
    }
};

// one sub-group of 16 lanes: lane j scores key kbase + j against the G query heads (the queries are uniform
// across the sub-group); for the V sum every lane owns 8 of the 128 dims
constexpr int INK_NSG = 8;  // sub-groups per work-group, each takes every INK_NSG-th batch of 16 keys

template <ggml_type KT, int G>
static void ink_attn_kernel(const ink_params p, const sycl::nd_item<3> & it, float * slm) {
    const sycl::sub_group sg   = it.get_sub_group();
    const int             lane = it.get_local_id(2) % INK_SG;
    const int             sgid = it.get_local_id(2) / INK_SG;
    const int             c    = it.get_group(0);       // chunk
    const int             g    = it.get_group(1);       // kv head
    const int64_t         qq   = it.get_group(2);       // flattened query (stream-major)
    const int64_t         is   = (int) qq / (int) p.n_q;  // stream (32-bit division)
    const int64_t         iq   = qq - is * p.n_q;       // query in stream

    const int64_t k0 = (int64_t) c * p.chunk;
    const int64_t k1 = sycl::min(p.n_kv, k0 + p.chunk);

    const float * qp[G];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        qp[h] = (const float *) (p.q + iq * p.nbq1 + (int64_t) (g * G + h) * p.nbq2 + is * p.nbq3);
    }

    const sycl::half * mrow = p.mask ? p.mask + iq * p.mask_nb1 + (is % p.mask_ne3) * p.mask_nb3 : nullptr;
    const int32_t *    irow = p.idx + qq * p.idx_nb1;
    const float *      trow = p.table + (qq * p.H + g * G) * p.n_bins;

    const char * kb = p.k + g * p.nbk2 + is * p.nbk3;
    const char * vb = p.v + g * p.nbv2 + is * p.nbv3;

    float M[G], S[G], o[G][INK_DL];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        M[h] = -INFINITY;
        S[h] = 0.0f;
#pragma unroll
        for (int i = 0; i < INK_DL; ++i) {
            o[h][i] = 0.0f;
        }
    }

    for (int64_t kbase = k0 + sgid * INK_SG; kbase < k1; kbase += INK_NSG * INK_SG) {
        const int64_t key   = kbase + lane;
        const bool    valid = key < k1;
        // a batch of 16 keys that the mask hides entirely (the unused slots of the sliding-window cache, the
        // future of a causal batch) costs no K/V reads
        if (mrow) {
            const bool vis = valid && (float) mrow[key] != -INFINITY;
            if (!sycl::any_of_group(sg, vis)) {
                continue;
            }
        }
        const char *  krow  = kb + sycl::min(key, k1 - 1) * p.nbk1;

        float s[G];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            s[h] = 0.0f;
        }
#pragma unroll 4
        for (int d8 = 0; d8 < INK_D / 8; ++d8) {
            float kr[8];
            ink_row<KT>::load(krow, d8, kr);
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const sycl::vec<float, 8> qv = *(const sycl::vec<float, 8> *) (qp[h] + d8 * 8);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s[h] += qv[i] * kr[i];
                }
            }
        }

        float mv  = -INFINITY;
        int   bin = 0;
        if (valid) {
            mv  = mrow ? (float) mrow[key] : 0.0f;
            bin = irow[key];
        }

        float pr[G];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float sh   = mv == -INFINITY ? -INFINITY : s[h] * p.scale + mv + trow[h * p.n_bins + bin];
            const float mnew = sycl::max(M[h], sycl::reduce_over_group(sg, sh, sycl::maximum<float>()));
            if (mnew == -INFINITY) {
                pr[h] = 0.0f;
                continue;
            }
            const float corr = sycl::native::exp(M[h] - mnew);
            pr[h]            = sh == -INFINITY ? 0.0f : sycl::native::exp(sh - mnew);
            S[h]             = S[h] * corr + sycl::reduce_over_group(sg, pr[h], sycl::plus<float>());
            M[h]             = mnew;
#pragma unroll
            for (int i = 0; i < INK_DL; ++i) {
                o[h][i] *= corr;
            }
        }

        const int64_t jlast = k1 - 1 - kbase;
#pragma unroll
        for (int j = 0; j < INK_SG; ++j) {
            float vr[INK_DL];
            ink_row<KT>::load(vb + (kbase + sycl::min<int64_t>(j, jlast)) * p.nbv1, lane, vr);
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float pj = sycl::select_from_group(sg, pr[h], j);
#pragma unroll
                for (int i = 0; i < INK_DL; ++i) {
                    o[h][i] += pj * vr[i];
                }
            }
        }
    }

    // merge the sub-groups of this work-group through SLM: [sg][h][M, S, o[128]]
    constexpr int ROW = 2 + INK_D;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        float * r = slm + (sgid * G + h) * ROW;
        if (lane == 0) {
            r[0] = M[h];
            r[1] = S[h];
        }
#pragma unroll
        for (int i = 0; i < INK_DL; ++i) {
            r[2 + lane * INK_DL + i] = o[h][i];
        }
    }
    sycl::group_barrier(it.get_group());

    const int64_t n_qt = p.n_q * p.n_stream;
    for (int t = it.get_local_id(2); t < G * INK_D; t += INK_NSG * INK_SG) {
        const int h  = t / INK_D;
        const int d  = t % INK_D;
        const int hh = g * G + h;
        float     Mx = -INFINITY;
#pragma unroll
        for (int k = 0; k < INK_NSG; ++k) {
            Mx = sycl::max(Mx, slm[(k * G + h) * ROW]);
        }
        float Sx = 0.0f, ox = 0.0f;
        if (Mx != -INFINITY) {
#pragma unroll
            for (int k = 0; k < INK_NSG; ++k) {
                const float * r = slm + (k * G + h) * ROW;
                if (r[0] == -INFINITY) {
                    continue;
                }
                const float w = sycl::native::exp(r[0] - Mx);
                Sx += r[1] * w;
                ox += r[2 + d] * w;
            }
        }
        if (p.n_chunks == 1) {
            if (p.sinks) {
                const float sk = p.sinks[hh];
                if (sk > Mx) {
                    const float ms = Mx == -INFINITY ? 0.0f : sycl::native::exp(Mx - sk);
                    Sx = Sx * ms + 1.0f;
                    ox *= ms;
                } else {
                    Sx += sycl::native::exp(sk - Mx);
                }
            }
            p.dst[(qq * p.H + hh) * p.dst_nb1 + d] = Sx == 0.0f ? 0.0f : ox / Sx;
        } else {
            float * pp = p.part + (((int64_t) c * n_qt + qq) * p.H + hh) * ROW;
            if (d == 0) {
                pp[0] = Mx;
                pp[1] = Sx;
            }
            pp[2 + d] = ox;
        }
    }
}

// merge the chunk partials of one (query, head): one work-group of INK_D work-items
static void ink_merge_kernel(const ink_params p, const sycl::nd_item<1> & it) {
    const int64_t row  = it.get_group(0);  // qq*H + hh
    const int     d    = it.get_local_id(0);
    const int64_t n_qt = p.n_q * p.n_stream;
    const int     hh   = (int) (row % p.H);

    float M = -INFINITY;
    for (int c = 0; c < p.n_chunks; ++c) {
        M = sycl::max(M, p.part[((int64_t) c * n_qt * p.H + row) * (2 + INK_D)]);
    }
    float sk = 0.0f;
    if (p.sinks) {
        sk = p.sinks[hh];
        M  = sycl::max(M, sk);
    }
    float S = 0.0f, o = 0.0f;
    if (M != -INFINITY) {
        for (int c = 0; c < p.n_chunks; ++c) {
            const float * pp = p.part + ((int64_t) c * n_qt * p.H + row) * (2 + INK_D);
            if (pp[0] == -INFINITY) {
                continue;
            }
            const float w = sycl::native::exp(pp[0] - M);
            S += pp[1] * w;
            o += pp[2 + d] * w;
        }
        if (p.sinks) {
            S += sycl::native::exp(sk - M);
        }
    }
    p.dst[row * p.dst_nb1 + d] = S == 0.0f ? 0.0f : o / S;
}

template <ggml_type KT, int G>
static void ink_launch(const ink_params & p, dpct::queue_ptr stream) {
    const int64_t n_qt = p.n_q * p.n_stream;
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(INK_NSG * G * (2 + INK_D)), cgh);
        cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(p.n_chunks, p.Hkv, n_qt * INK_NSG * INK_SG),
                                           sycl::range<3>(1, 1, INK_NSG * INK_SG)),
                         [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(INK_SG)]] {
                             ink_attn_kernel<KT, G>(p, it, slm.get_multi_ptr<sycl::access::decorated::no>().get());
                         });
    });
    if (p.n_chunks > 1) {
        stream->parallel_for(sycl::nd_range<1>(sycl::range<1>(n_qt * p.H * INK_D), sycl::range<1>(INK_D)),
                             [=](sycl::nd_item<1> it) { ink_merge_kernel(p, it); });
    }
}

}  // namespace

bool ggml_sycl_fattn_ink_supported(const ggml_tensor * dst) {
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * table = dst->src[6];
    const ggml_tensor * idx   = dst->src[7];
    if (!table || !idx || dst->src[5]) {
        return false;
    }
    float max_bias = 0.0f, softcap = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || softcap != 0.0f) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || Q->ne[0] != INK_D || K->ne[0] != INK_D ||
        V->ne[0] != INK_D || K->type != V->type || (K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0)) {
        return false;
    }
    const int64_t G = Q->ne[2] / K->ne[2];
    if (Q->ne[2] % K->ne[2] != 0 || (G != 1 && G != 2 && G != 3 && G != 4) || K->ne[2] != V->ne[2]) {
        return false;
    }
    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1)) {
        return false;
    }
    if (sinks && (sinks->type != GGML_TYPE_F32 || !ggml_is_contiguous(sinks))) {
        return false;
    }
    if (table->type != GGML_TYPE_F32 || !ggml_is_contiguous(table) || table->ne[1] != Q->ne[2] ||
        idx->type != GGML_TYPE_I32 || idx->nb[0] != sizeof(int32_t) || idx->ne[0] < K->ne[1]) {
        return false;
    }
    if (Q->nb[0] != sizeof(float) || (K->ne[3] != Q->ne[3] && K->ne[3] != 1)) {
        return false;
    }
    return true;
}

void ggml_sycl_fattn_ink(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    if (ggml_sycl_fattn_ink_xmx(ctx, dst) || ggml_sycl_fattn_ink_dec(ctx, dst)) {
        return;
    }
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * table = dst->src[6];
    const ggml_tensor * idx   = dst->src[7];

    ink_params p{};
    p.q      = (const char *) Q->data;
    p.k      = (const char *) K->data;
    p.v      = (const char *) V->data;
    p.mask   = mask ? (const sycl::half *) mask->data : nullptr;
    p.sinks  = sinks ? (const float *) sinks->data : nullptr;
    p.table  = (const float *) table->data;
    p.idx    = (const int32_t *) idx->data;
    p.dst    = (float *) dst->data;
    p.n_kv   = K->ne[1];
    p.n_q    = Q->ne[1];
    p.n_stream = Q->ne[3];
    p.H      = Q->ne[2];
    p.Hkv    = K->ne[2];
    p.n_bins = table->ne[0];
    p.nbq1 = Q->nb[1]; p.nbq2 = Q->nb[2]; p.nbq3 = Q->nb[3];
    p.nbk1 = K->nb[1]; p.nbk2 = K->nb[2]; p.nbk3 = K->ne[3] == 1 ? 0 : K->nb[3];
    p.nbv1 = V->nb[1]; p.nbv2 = V->nb[2]; p.nbv3 = V->ne[3] == 1 ? 0 : V->nb[3];
    if (mask) {
        p.mask_nb1 = mask->nb[1] / sizeof(sycl::half);
        p.mask_nb3 = mask->nb[3] / sizeof(sycl::half);
        p.mask_ne3 = mask->ne[3];
    }
    p.idx_nb1 = idx->nb[1] / sizeof(int32_t);
    p.dst_nb1 = dst->nb[1] / sizeof(float);
    memcpy(&p.scale, (const float *) dst->op_params + 0, sizeof(float));

    // enough work-groups to fill the GPU: split long KV ranges when there are few queries
    const int64_t n_qt     = p.n_q * p.n_stream;
    const int64_t base_wgs = n_qt * p.Hkv;
    int64_t       chunks   = 1;
    static const int64_t min_chunk = getenv("GGML_SYCL_FA_INK_CHUNK") ? atoll(getenv("GGML_SYCL_FA_INK_CHUNK")) : 128;
    if (base_wgs < 256) {
        chunks = std::min<int64_t>((256 + base_wgs - 1) / base_wgs, (p.n_kv + min_chunk - 1) / min_chunk);
        chunks = std::max<int64_t>(chunks, 1);
    }
    p.chunk    = (p.n_kv + chunks - 1) / chunks;
    p.chunk    = (p.chunk + INK_SG - 1) / INK_SG * INK_SG;
    p.n_chunks = (int) ((p.n_kv + p.chunk - 1) / p.chunk);

    dpct::queue_ptr stream = ctx.stream();
    ggml_sycl_pool_alloc<float> part(ctx.pool());
    if (p.n_chunks > 1) {
        p.part = part.alloc((size_t) p.n_chunks * n_qt * p.H * (2 + INK_D));
    }

    const int G = (int) (p.H / p.Hkv);
#define INK_CASE(T, GG) if (K->type == T && G == GG) { ink_launch<T, GG>(p, stream); return; }
    INK_CASE(GGML_TYPE_F16, 1) INK_CASE(GGML_TYPE_F16, 2) INK_CASE(GGML_TYPE_F16, 3) INK_CASE(GGML_TYPE_F16, 4)
    INK_CASE(GGML_TYPE_Q8_0, 1) INK_CASE(GGML_TYPE_Q8_0, 2) INK_CASE(GGML_TYPE_Q8_0, 3) INK_CASE(GGML_TYPE_Q8_0, 4)
#undef INK_CASE
    GGML_ABORT("fattn-ink: unsupported case");
}
