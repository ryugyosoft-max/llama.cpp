// [a770] Decode flash attention with the indexed relative-position bias (Inkling 2), ESIMD.
// A thread takes one KV head (its G query heads share the K/V reads), one query and a contiguous range of keys,
// 16 keys at a time: the 16 K rows are loaded together (memory-level parallelism), dequantized row by row and
// dotted with the G pre-scaled queries; mask, bias and an online softmax run on 16-wide vectors; then the 16 V rows
// are loaded together and accumulated into G x 128 f32 outputs. Partials of the key ranges are merged by a second
// kernel (flash-decoding) when a range does not cover all keys.

#include "fattn-ink.hpp"
#include "common.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace {
namespace esimd   = sycl::ext::intel::esimd;
namespace syclexp = sycl::ext::oneapi::experimental;

constexpr int D = 128;

struct inkd_params {
    const char *       q;
    const char *       k;
    const char *       v;
    const sycl::half * mask;
    const float *      table;
    const int32_t *    idx;
    float *            dst;
    float *            part;  // [n_chunks][n_qt][H][2 + D] when split
    int64_t n_kv, n_q, n_stream, H, Hkv, n_bins;
    int64_t nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbv1, nbv2, nbv3;
    int64_t mask_nb1, mask_nb3, mask_ne3, idx_nb1, dst_nb1;
    float   scale;
    int64_t chunk;
    int     n_chunks;
    const float * sinks;
};

// one K/V row of D values: f16 (64 dwords) or q8_0 (4 blocks of [d f16][32 x int8] = 34 dwords)
template <bool Q8> constexpr int ROW_DW = Q8 ? 34 : 64;

template <bool Q8> ESIMD_INLINE esimd::simd<uint32_t, ROW_DW<Q8>> raw_row(const char * r) {
    using namespace esimd;
    // LSC block loads (one address per message): the cache hints select the LSC path, which takes 4-byte aligned rows
    constexpr properties props{ cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<4> };
    if constexpr (Q8) {
        simd<uint32_t, 34> w;
        w.template select<32, 1>(0) = block_load<uint32_t, 32>((const uint32_t *) r, props);
        w.template select<2, 1>(32) = block_load<uint32_t, 2>((const uint32_t *) r + 32, props);
        return w;
    } else {
        return block_load<uint32_t, 64>((const uint32_t *) r, props);
    }
}

template <bool Q8> ESIMD_INLINE esimd::simd<float, D> deq_row(esimd::simd<uint32_t, ROW_DW<Q8>> w) {
    using namespace esimd;
    if constexpr (Q8) {
        auto            b = w.template bit_cast_view<int8_t>();
        auto            h = w.template bit_cast_view<sycl::half>();
        simd<float, D>  out;
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const float     d = (float) (sycl::half) h[17 * blk];
            simd<float, 32> v = b.template select<32, 1>(34 * blk + 2);
            out.template select<32, 1>(32 * blk) = v * d;
        }
        return out;
    } else {
        simd<sycl::half, D> hv = w.template bit_cast_view<sycl::half>();
        return simd<float, D>(hv);
    }
}

ESIMD_INLINE float sexp(float x) {
    return esimd::exp(esimd::simd<float, 1>(x))[0];
}

template <bool Q8, int G> struct inkd_kernel {
    inkd_params p;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace esimd;
        // 32-bit index math: 64-bit division is emulated (thousands of cycles each)
        const int     tid = (int) it.get_global_id(0);
        const int     nch = p.n_chunks;
        const int     hkv = (int) p.Hkv;
        const int     nq  = (int) p.n_q;
        const int     c   = tid % nch;
        const int     r   = tid / nch;
        const int     g   = r % hkv;
        const int     qq  = r / hkv;  // flattened query
        const int     is  = qq / nq;
        const int     iq  = qq - is * nq;
        const int     k0  = c * (int) p.chunk;
        const int     k1  = (int) p.n_kv < k0 + (int) p.chunk ? (int) p.n_kv : k0 + (int) p.chunk;

        simd<float, G * D> Q;
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float * qp = (const float *) (p.q + iq * p.nbq1 + (int64_t) (g * G + h) * p.nbq2 + is * p.nbq3);
            Q.template select<D, 1>(h * D) = block_load<float, D>(qp) * p.scale;
        }
        simd<float, G * D> O = 0.0f;
        simd<float, G>     M = -INFINITY, L = 0.0f;

        const char *       kb   = p.k + (int64_t) g * p.nbk2 + is * p.nbk3;
        const char *       vb   = p.v + (int64_t) g * p.nbv2 + is * p.nbv3;
        const sycl::half * mrow = p.mask ? p.mask + iq * p.mask_nb1 + (p.mask_ne3 == 1 ? 0 : (is % (int) p.mask_ne3) * p.mask_nb3) : nullptr;
        const int32_t *    irow = p.idx + qq * p.idx_nb1;
        const float *      trow = p.table + (qq * p.H + (int64_t) g * G) * p.n_bins;
        const simd<int, 16> lane(0, 1);

        for (int kt = k0; kt < k1; kt += 16) {
            const int     nk = (int) (k1 - kt < 16 ? k1 - kt : 16);
            simd_mask<16> in = lane < nk;
            simd<float, 16> mk = 0.0f;
            if (mrow) {
                simd<sycl::half, 16> mh = gather<sycl::half, 16>(mrow + kt, simd<uint32_t, 16>(0, 2), in);
                mk = mh;
                mk.merge(simd<float, 16>(-INFINITY), !in);
                if (!(mk > -INFINITY).any()) {
                    continue;
                }
            } else {
                mk.merge(simd<float, 16>(-INFINITY), !in);
            }
            simd<int32_t, 16> bins = 0;
            bins.merge(gather<int32_t, 16>(irow + kt, simd<uint32_t, 16>(0, 4), in), in);

            // scores: the 16 raw K rows first, then dequantize and dot
            simd<float, G * 16> sc;
            {
                simd<uint32_t, 16 * ROW_DW<Q8>> raw;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int jj = j < nk ? j : nk - 1;
                    raw.template select<ROW_DW<Q8>, 1>(j * ROW_DW<Q8>) = raw_row<Q8>(kb + (kt + jj) * p.nbk1);
                }
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    simd<float, D> kf = deq_row<Q8>(raw.template select<ROW_DW<Q8>, 1>(j * ROW_DW<Q8>));
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        simd<float, D> pr = kf * Q.template select<D, 1>(h * D);
                        sc[h * 16 + j]    = reduce<float>(pr, std::plus<>());
                    }
                }
            }
            simd<float, G * 16> pw;
            simd<float, G>      corr;
#pragma unroll
            for (int h = 0; h < G; ++h) {
                simd<float, 16> bias = gather<float, 16>(trow + h * p.n_bins, simd<uint32_t, 16>(bins) * 4u);
                simd<float, 16> s    = sc.template select<16, 1>(h * 16) + mk + bias;
                s.merge(simd<float, 16>(-INFINITY), mk == -INFINITY);
                const float mt = hmax<float>(s);
                const float mo = M[h];
                const float mn = mo > mt ? mo : mt;
                // mn is finite: at least one key of the batch is visible
                const float co = mo == -INFINITY ? 0.0f : sexp(mo - mn);
                simd<float, 16> e = exp(s - mn);
                e.merge(simd<float, 16>(0.0f), s == -INFINITY);
                pw.template select<16, 1>(h * 16) = e;
                L[h]    = L[h] * co + reduce<float>(e, std::plus<>());
                M[h]    = mn;
                corr[h] = co;
            }
#pragma unroll
            for (int h = 0; h < G; ++h) {
                O.template select<D, 1>(h * D) = O.template select<D, 1>(h * D) * corr[h];
            }
            // values
            {
                simd<uint32_t, 16 * ROW_DW<Q8>> raw;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int jj = j < nk ? j : nk - 1;
                    raw.template select<ROW_DW<Q8>, 1>(j * ROW_DW<Q8>) = raw_row<Q8>(vb + (kt + jj) * p.nbv1);
                }
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    simd<float, D> vf = deq_row<Q8>(raw.template select<ROW_DW<Q8>, 1>(j * ROW_DW<Q8>));
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        O.template select<D, 1>(h * D) += vf * (float) pw[h * 16 + j];
                    }
                }
            }
        }

        if (p.n_chunks > 1) {
#pragma unroll
            for (int h = 0; h < G; ++h) {
                float * pp = p.part + (((int64_t) c * p.n_stream * p.n_q + qq) * p.H + g * G + h) * (2 + D);
                simd<float, 2> ml;
                ml[0] = M[h];
                ml[1] = L[h];
                scatter<float, 2>(pp, simd<uint32_t, 2>(0, 4), ml);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    scatter<float, 16>(pp + 2 + 16 * j, simd<uint32_t, 16>(0, 4),
                                       simd<float, 16>(O.template select<16, 1>(h * D + 16 * j)));
                }
            }
            return;
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            float l = L[h], f = 1.0f;
            if (p.sinks) {
                const float sk  = p.sinks[g * G + h];
                const float m   = M[h];
                const float big = m > sk ? m : sk;
                f = m == -INFINITY ? 0.0f : sexp(m - big);
                l = l * f + sexp(sk - big);
            }
            const float     inv = l == 0.0f ? 0.0f : f / l;
            float *         out = p.dst + (qq * p.H + g * G + h) * p.dst_nb1;
            simd<float, D>  row = O.template select<D, 1>(h * D) * inv;
            block_store<float, D>(out, row);
        }
    }

    auto get(syclexp::properties_tag) const { return syclexp::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// merge the key-range partials of each (query, head) row: a work-group of D work-items; the chunk weights are
// computed in parallel (one chunk per work-item, chunks <= D * 4), then each work-item sums its output dim with
// independent loads in flight
void inkd_merge(dpct::queue_ptr q, const inkd_params p) {
    const int64_t n_rows = p.n_stream * p.n_q * p.H;
    q->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> w(sycl::range<1>(4 * D), cgh);
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_rows * D), sycl::range<1>(D)), [=](sycl::nd_item<1> it) {
            const int     row = (int) it.get_group(0);
            const int     d   = (int) it.get_local_id(0);
            const int     hh  = row % (int) p.H;
            const int64_t cs  = n_rows * (2 + D);
            const int     nc  = p.n_chunks;
            float mc[4], sc[4];
            float M = -INFINITY;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int c = d + u * D;
                mc[u] = c < nc ? p.part[c * cs + row * (2 + D)] : -INFINITY;
                sc[u] = c < nc ? p.part[c * cs + row * (2 + D) + 1] : 0.0f;
                M     = sycl::max(M, mc[u]);
            }
            M              = sycl::reduce_over_group(it.get_group(), M, sycl::maximum<float>());
            const float sk = p.sinks ? p.sinks[hh] : -INFINITY;
            M              = sycl::max(M, sk);
            float S        = 0.0f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float wc = mc[u] == -INFINITY || M == -INFINITY ? 0.0f : sycl::native::exp(mc[u] - M);
                w[d + u * D]   = wc;
                S += sc[u] * wc;
            }
            S = sycl::reduce_over_group(it.get_group(), S, sycl::plus<float>());
            if (p.sinks && M != -INFINITY) {
                S += sycl::native::exp(sk - M);
            }
            sycl::group_barrier(it.get_group());
            const float * pp = p.part + row * (2 + D) + 2 + d;
            float         o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            int           c  = 0;
            for (; c + 4 <= nc; c += 4) {
                o0 += w[c] * pp[c * cs];
                o1 += w[c + 1] * pp[(c + 1) * cs];
                o2 += w[c + 2] * pp[(c + 2) * cs];
                o3 += w[c + 3] * pp[(c + 3) * cs];
            }
            for (; c < nc; ++c) {
                o0 += w[c] * pp[c * cs];
            }
            const float o = (o0 + o1) + (o2 + o3);
            p.dst[(int64_t) row * p.dst_nb1 + d] = S == 0.0f ? 0.0f : o / S;
        });
    });
}
}  // namespace

bool ggml_sycl_fattn_ink_dec(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    static const int mode = getenv("GGML_SYCL_FA_INK_DEC") ? atoi(getenv("GGML_SYCL_FA_INK_DEC")) : 1;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * table = dst->src[6];
    const ggml_tensor * idx   = dst->src[7];
    const int64_t       n_qt  = Q->ne[1] * Q->ne[3];
    if (!mode || n_qt > 8 || Q->ne[0] != D || K->ne[0] != D || V->ne[0] != D || K->type != V->type ||
        (K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0) || Q->ne[2] % K->ne[2] != 0 ||
        Q->ne[2] / K->ne[2] != 3 || K->nb[1] % 4 || V->nb[1] % 4 || K->nb[2] % 4 || V->nb[2] % 4 ||
        ((uintptr_t) K->data % 4) || ((uintptr_t) V->data % 4) || Q->nb[1] % 16 || Q->nb[2] % 16 ||
        ((uintptr_t) Q->data % 16) || dst->nb[1] % 16 || ((uintptr_t) dst->data % 16) ||
        K->ne[1] * K->nb[1] >= ((int64_t) 1 << 32) || V->ne[1] * V->nb[1] >= ((int64_t) 1 << 32) ||
        (mask && (mask->nb[1] % 2 || mask->type != GGML_TYPE_F16)) || idx->nb[1] % 4) {
        return false;
    }
    inkd_params p{};
    p.q = (const char *) Q->data; p.k = (const char *) K->data; p.v = (const char *) V->data;
    p.mask = mask ? (const sycl::half *) mask->data : nullptr;
    p.sinks = sinks ? (const float *) sinks->data : nullptr;
    p.table = (const float *) table->data; p.idx = (const int32_t *) idx->data; p.dst = (float *) dst->data;
    p.n_kv = K->ne[1]; p.n_q = Q->ne[1]; p.n_stream = Q->ne[3]; p.H = Q->ne[2]; p.Hkv = K->ne[2]; p.n_bins = table->ne[0];
    p.nbq1 = Q->nb[1]; p.nbq2 = Q->nb[2]; p.nbq3 = Q->nb[3];
    p.nbk1 = K->nb[1]; p.nbk2 = K->nb[2]; p.nbk3 = K->ne[3] == 1 ? 0 : K->nb[3];
    p.nbv1 = V->nb[1]; p.nbv2 = V->nb[2]; p.nbv3 = V->ne[3] == 1 ? 0 : V->nb[3];
    if (mask) {
        p.mask_nb1 = mask->nb[1] / 2; p.mask_nb3 = mask->nb[3] / 2; p.mask_ne3 = mask->ne[3];
    }
    p.idx_nb1 = idx->nb[1] / 4; p.dst_nb1 = dst->nb[1] / 4;
    memcpy(&p.scale, (const float *) dst->op_params + 0, sizeof(float));

    // about 1024 threads (two per XVE in the 256-register mode), at least 32 keys each
    static const int64_t target = getenv("GGML_SYCL_FA_INK_DEC_THREADS") ? atoll(getenv("GGML_SYCL_FA_INK_DEC_THREADS")) : 1024;
    const int64_t base  = n_qt * p.Hkv;
    int64_t       chunk = (p.n_kv * base + target - 1) / target;
    static const int64_t min_chunk = getenv("GGML_SYCL_FA_INK_DEC_MIN") ? atoll(getenv("GGML_SYCL_FA_INK_DEC_MIN")) : 16;
    chunk               = std::max<int64_t>(min_chunk, (chunk + 15) / 16 * 16);
    chunk               = std::max<int64_t>(chunk, (p.n_kv + 4 * D - 1) / (4 * D));
    chunk               = (chunk + 15) / 16 * 16;
    p.chunk             = chunk;
    p.n_chunks          = (int) ((p.n_kv + chunk - 1) / chunk);
    ggml_sycl_pool_alloc<float> part(ctx.pool());
    if (p.n_chunks > 1) {
        p.part = part.alloc((size_t) p.n_chunks * n_qt * p.H * (2 + D));
    }
    static const int skip = getenv("GGML_SYCL_FA_INK_DEC_SKIP") ? atoi(getenv("GGML_SYCL_FA_INK_DEC_SKIP")) : 0;  // timing only
    const size_t n_thr = (size_t) base * p.n_chunks;
    const sycl::nd_range<1> nr(sycl::range<1>(n_thr), sycl::range<1>(1));
    if (skip & 2) {
    } else if (K->type == GGML_TYPE_Q8_0) {
        ctx.stream()->parallel_for(nr, inkd_kernel<true, 3>{ p });
    } else {
        ctx.stream()->parallel_for(nr, inkd_kernel<false, 3>{ p });
    }
    if (p.n_chunks > 1 && !(skip & 1)) {
        inkd_merge(ctx.stream(), p);
    }
    return true;
}
