// [a770] Prompt-processing flash attention with the indexed relative-position bias (Inkling 2) on DG2's XMX units.
// ESIMD, 8-wide DPAS on f16. One thread = 8 queries of one query head; per 16 keys:
//   S^T[8 keys][8 q] = K[8 keys][16 dims] . Q^T  (8 DPAS per 8 keys: K rows are the A operand as stored, Q^T is a
//                                                 VNNI B operand built once per thread)
//   S[8 q][16 keys] = transpose, + mask + table[idx[k, q], h, q], online softmax
//   O[8 q][128] += P[8 q][16 keys] . V[16 keys][128]  (16 DPAS, V pairs of keys interleaved into VNNI B operands)
// O is 8 x 128 f32 in registers (the 256-register mode). Queries are pre-scaled; fully masked key tiles are skipped.

#include "fattn-ink.hpp"
#include "common.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace {
namespace esimd   = sycl::ext::intel::esimd;
namespace xmx     = sycl::ext::intel::esimd::xmx;
namespace syclexp = sycl::ext::oneapi::experimental;

struct inkx_params {
    const char *       q;
    const char *       k;
    const char *       v;
    const sycl::half * mask;
    const float *      sinks;
    const float *      table;
    const int32_t *    idx;
    float *            dst;
    int64_t n_kv, n_q, n_stream, H, Hkv, n_bins;
    int64_t nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbv1, nbv2, nbv3;
    int64_t mask_nb1, mask_nb3, mask_ne3, idx_nb1, dst_nb1;
    float   scale;
    int     n_qb;           // query blocks of 8 per stream
    const int32_t * range;
    int dbg;           // GGML_SYCL_FA_INK_XMX bits for ablation timing (wrong results): 2 no bias, 4 no mask, 8 no K/V loads
    float * part;      // [n_chunks][n_q_tot][H][2 + D] when split along the keys
    int64_t chunk;     // keys per chunk (multiple of 16)
    int     n_chunks;
    int64_t n_wg;      // work-groups per chunk
    int     idx_al;    // [a770] idx rows 64-byte aligned: block loads of 16 bins  // per (stream, work-group of WT query blocks): first, last+1 16-key tile with an unmasked key
    const uint8_t * flags;  // [a770] per (stream, query block of 8, 16-key tile): 1 mask all zero, 2 bins all far,
                            // 4 mask all -inf (see inkx_flags); nullptr: none
    int64_t n_tiles;
};

constexpr int D  = 128;
constexpr int WT = 8;                 // threads (query blocks of 8) per work-group, same query head
constexpr int TILE_B = 16 * D * 2;    // bytes of a 16-key K or V tile (f16)

// one K or V row of D values as f16 dwords: f16 as stored, or q8_0 (4 blocks of [d f16][32 x int8]) dequantized
template <bool Q8> ESIMD_INLINE esimd::simd<uint32_t, 64> inkx_row(const char * r) {
    using namespace esimd;
    if constexpr (!Q8) {
        return block_load<uint32_t, 64>((const uint32_t *) r);
    } else {
        // 136 bytes, 4-byte aligned: 34 dwords. [a770] LSC block loads (one address a message; the cache hints
        // select the LSC path, which takes 4-byte aligned rows) instead of gathers of 32 addresses
        constexpr properties props{ cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>, alignment<4> };
        simd<uint32_t, 34> w;
        w.template select<32, 1>(0) = block_load<uint32_t, 32>((const uint32_t *) r, props);
        w.template select<2, 1>(32) = block_load<uint32_t, 2>((const uint32_t *) r + 32, props);
        auto               b = w.template bit_cast_view<int8_t>();
        auto               h = w.template bit_cast_view<sycl::half>();
        simd<sycl::half, D> out;
        // [a770] in half: q * d needs at most 19 significant bits, so the one rounding of the half product gives
        // the bits of the f32 product rounded to half
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const sycl::half     d = h[17 * blk];
            simd<sycl::half, 32> v = b.template select<32, 1>(34 * blk + 2);
            out.template select<32, 1>(32 * blk) = v * d;
        }
        return out.template bit_cast_view<uint32_t>();
    }
}

// [a770] SD (split D): two threads a query block, each with half of O (64 dims, 64 registers instead of 128): Q^T
// fits in the freed registers, so the work-group's SLM is the 8 KB K/V tile alone and 4 work-groups of 16 threads
// fit an Xe-core (the Q slots made it 24 KB: about 1.5 threads an XVE, too few to hide a tile's latency). QK and the
// softmax are done by both threads of a block; threads 0..7 stage the K rows, 8..15 the V rows.
#ifndef INKX_KD
#define INKX_KD 2
#endif
template <bool Q8, bool SD = false> struct inkx_kernel {
    inkx_params p;
    static constexpr int DO = SD ? D / 2 : D;  // dims of O in this thread
    static constexpr int NC = DO / 8;          // its [8 q][8 d] chunks

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace esimd;
        slm_init<SD ? 2 * TILE_B : 2 * TILE_B + WT * 2048>();
        const int     lid = (int) it.get_local_id(0);
        const int     lt  = SD ? lid % WT : lid;      // query block in the work-group
        const int     dh  = SD ? lid / WT : 0;        // half of D
        const int     ch  = (int) (it.get_group(0) / p.n_wg);
        const int64_t wg  = it.get_group(0) % p.n_wg;
        const int     hh  = (int) (wg % p.H);
        const int64_t wqg = wg / p.H;                  // (stream, group of WT query blocks)
        const int     n_wq = (p.n_qb + WT - 1) / WT;
        const int64_t is  = wqg / n_wq;
        const int64_t qb  = (wqg % n_wq) * WT + lt;
        const bool    active = qb < p.n_qb;
        const int64_t q0  = qb * 8;
        const int     G   = (int) (p.H / p.Hkv);
        const int     g   = hh / G;
        const int     nq  = (int) (p.n_q - q0 < 8 ? (int) (p.n_q - q0) : 8);

        // Q^T as 8 VNNI B operands (one per 16-dim step): dword (kp, n) = dims 16s + 2kp, +1 of query n
        simd<sycl::half, 8 * D> qh;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int64_t qn = active ? q0 + (n < nq ? n : nq - 1) : 0;
            const float * qp = (const float *) (p.q + qn * p.nbq1 + (int64_t) hh * p.nbq2 + is * p.nbq3);
            simd<float, D> qf = block_load<float, D>(qp);
            qh.template select<D, 1>(n * D) = qf * p.scale;
        }
        simd<uint32_t, 8 * 64> qd = qh.template bit_cast_view<uint32_t>();  // [n][64 dword pairs]
        // [s][kp][n] in this thread's SLM slot (keeps 64 GRFs free for the inner loop); SD: in registers
        const uint32_t qslm = 2 * TILE_B + lt * 2048;
        simd<uint32_t, SD ? 512 : 64> qreg;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            simd<uint32_t, 64> t;
#pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
                t.template select<8, 1>(kp * 8) = qd.template select<8, 64>(8 * s + kp);
            }
            if constexpr (SD) {
                qreg.template select<64, 1>(s * 64) = t;
            } else {
                slm_block_store<uint32_t, 64>(qslm + s * 256, t);
            }
        }

        simd<float, 8 * DO> O = 0.0f;  // [q][d]... kept as NC chunks of [8 q][8 d]
        simd<float, 8>     M = -INFINITY;
        simd<float, 8>     L = 0.0f;

        const char *  kb   = p.k + (int64_t) g * p.nbk2 + is * p.nbk3;
        const char *  vb   = p.v + (int64_t) g * p.nbv2 + is * p.nbv3;
        const int64_t qq0  = is * p.n_q + q0;  // flattened query index of row 0

        // [a770] the bias of the last bin (distance >= extent, the far keys of the full-attention layers) per row
        simd<float, 8> tex;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int64_t qq = active ? qq0 + (q < nq ? q : nq - 1) : is * p.n_q;
            tex[q] = p.table[(qq * p.H + hh) * p.n_bins + p.n_bins - 1];
        }
        const int32_t far_bin = (int32_t) p.n_bins - 1;
        // [a770] hoisted: a 64-bit remainder in the key loop was a call to an emulation routine every tile
        const sycl::half * mrow0 = p.mask + (is % p.mask_ne3) * p.mask_nb3;
        // the mask, bin and table rows of the 8 queries, once (64-bit address arithmetic per row and tile was a
        // good part of the loop)
        const sycl::half * mrow[8];
        const int32_t *    irow[8];
        const float *      trow[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int64_t iq = active ? q0 + (q < nq ? q : nq - 1) : 0;
            const int64_t qq = active ? qq0 + (q < nq ? q : nq - 1) : is * p.n_q;
            mrow[q] = mrow0 + iq * p.mask_nb1;
            irow[q] = p.idx + qq * p.idx_nb1;
            trow[q] = p.table + (qq * p.H + hh) * p.n_bins;
        }

        const uint8_t * frow = p.flags && active ? p.flags + (is * p.n_qb + qb) * p.n_tiles : nullptr;
        int64_t kt_lo = (int64_t) p.range[2 * wqg] * 16;
        int64_t kt_hi = (int64_t) p.range[2 * wqg + 1] * 16;
        kt_lo = kt_lo > ch * p.chunk ? kt_lo : ch * p.chunk;
        kt_hi = kt_hi < (ch + 1) * p.chunk ? kt_hi : (ch + 1) * p.chunk;
        // [a770] this thread's K and V rows (keys 2lt, 2lt + 1 of each tile), advanced by a tile each step instead of
        // a 64-bit multiply per row and tile
        const char * kp0 = kb + (kt_lo + lt * 2) * p.nbk1;
        const char * vp0 = vb + (kt_lo + lt * 2) * p.nbv1;
        const bool   do_k = !SD || dh == 0, do_v = !SD || dh == 1;
        const int64_t kstep = 16 * p.nbk1, vstep = 16 * p.nbv1;
        for (int64_t kt = kt_lo; kt < kt_hi; kt += 16, kp0 += kstep, vp0 += vstep) {
            const int64_t kl0 = p.n_kv - kt < 16 ? p.n_kv - kt : 16;
            // the work-group's threads load the 16-key K and V tiles into SLM, keys 2lt and 2lt+1 each, already in the
            // DPAS layouts: K as A operands [s][key/8][key%8][8 dwords], V as VNNI B operands [c][kp][8 dims] (dword =
            // dims of keys 2kp, 2kp+1)
            barrier();
            {
                const int key0 = lt * 2;
                simd<uint32_t, 64> kr0 = 0, kr1 = 0, vr0 = 0, vr1 = 0;
                if (p.dbg & 8) {
                } else if (key0 < kl0) {
                    if (do_k) {
                        kr0 = inkx_row<Q8>(kp0);
                    }
                    if (do_v) {
                        vr0 = inkx_row<Q8>(vp0);
                    }
                }
                if (key0 + 1 < kl0) {
                    if (do_k) {
                        kr1 = inkx_row<Q8>(kp0 + p.nbk1);
                    }
                    if (do_v) {
                        vr1 = inkx_row<Q8>(vp0 + p.nbv1);
                    }
                }
                const uint32_t ko0 = (key0 / 8) * 256 + (key0 % 8) * 32;
                if (do_k) {
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    slm_block_store<uint32_t, 8>(s * 512 + ko0, kr0.template select<8, 1>(s * 8));
                    slm_block_store<uint32_t, 8>(s * 512 + ko0 + 32, kr1.template select<8, 1>(s * 8));
                }
                }
                if (do_v) {
                simd<sycl::half, 128> v0 = vr0.template bit_cast_view<sycl::half>();
                simd<sycl::half, 128> v1 = vr1.template bit_cast_view<sycl::half>();
                simd<sycl::half, 256> vi;
                vi.template select<128, 2>(0) = v0;
                vi.template select<128, 2>(1) = v1;
                simd<uint32_t, 128> vd = vi.template bit_cast_view<uint32_t>();  // dword d = dim d of both keys
#pragma unroll
                for (int c = 0; c < 16; ++c) {
                    slm_block_store<uint32_t, 8>(TILE_B + c * 256 + lt * 32, vd.template select<8, 1>(c * 8));
                }
                }
            }
            barrier();
            if (!active) {
                continue;
            }
            // [a770] the tile's flags from the pre-pass: the mask and bin rows are read once per call there, not once
            // per head here (at 32K keys those reads were 4 GB a call)
            const int fl = frow ? (int) frow[kt / 16] : 0;
            if (fl & 4) {
                continue;
            }
            // mask of the 8 query rows x 16 keys: one branch for the tile, not one per row
            simd<sycl::half, 8 * 16> mk;  // half: 8 registers, not 16 (the loop spilled)
            if ((p.dbg & 4) || (fl & 1)) {
                mk = 0.0f;
            } else if (kt + 16 <= p.n_kv) {
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    mk.template select<16, 1>(q * 16) = block_load<sycl::half, 16>(mrow[q] + kt);
                }
            } else {
                simd<uint32_t, 16> off(0, 2);
                simd_mask<16>      in = simd<int, 16>(0, 1) < (int) (p.n_kv - kt);
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    simd<sycl::half, 16> mh = gather<sycl::half, 16>(mrow[q] + kt, off, in);
                    mh.merge(simd<sycl::half, 16>(-INFINITY), !in);
                    mk.template select<16, 1>(q * 16) = mh;
                }
            }
            if (!(fl & 1) && !(mk > (sycl::half) -INFINITY).any()) {
                continue;
            }
            // S^T = K . Q^T for keys kt..kt+7 and kt+8..kt+15
            simd<float, 64> st0 = 0.0f, st1 = 0.0f;
            const int64_t   kl  = p.n_kv - kt < 16 ? p.n_kv - kt : 16;
            (void) kl;
            {
                // [a770] the K (and Q) operands of step s + 1 are loaded before the dpas of step s: loaded right
                // before its dpas into one register block, every step waited a whole SLM round trip
                constexpr int      KD = INKX_KD;  // operand sets in flight
                simd<uint32_t, 64> ka0[KD], ka1[KD], qb[KD];
                auto ld = [&](const int s, const int bf) SYCL_ESIMD_FUNCTION {
                    ka0[bf] = slm_block_load<uint32_t, 64>(s * 512);
                    ka1[bf] = slm_block_load<uint32_t, 64>(s * 512 + 256);
                    if constexpr (SD) {
                        qb[bf] = qreg.template select<64, 1>(s * 64);
                    } else {
                        qb[bf] = slm_block_load<uint32_t, 64>(qslm + s * 256);
                    }
                };
#pragma unroll
                for (int s = 0; s < KD - 1; ++s) {
                    ld(s, s);
                }
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    if (s + KD - 1 < 8) {
                        ld(s + KD - 1, (s + KD - 1) % KD);
                    }
                    simd<sycl::half, 128> bh = qb[s % KD].template bit_cast_view<sycl::half>();
                    st0 = xmx::dpas<8, 8, float, float>(st0, bh, simd<sycl::half, 128>(ka0[s % KD].template bit_cast_view<sycl::half>()));
                    st1 = xmx::dpas<8, 8, float, float>(st1, bh, simd<sycl::half, 128>(ka1[s % KD].template bit_cast_view<sycl::half>()));
                }
            }
            // S[q][16] from S^T[key][q], plus the bias
            simd<float, 8 * 16> sc;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                sc.template select<8, 1>(q * 16)     = st0.template select<8, 8>(q);
                sc.template select<8, 1>(q * 16 + 8) = st1.template select<8, 8>(q);
            }
            if (fl & 2) {
                sc += tex.template replicate_vs_w_hs<8, 1, 16, 0>(0);
            } else if (!(p.dbg & 2)) {
                simd<int32_t, 8 * 16> bins = 0;
                if (p.idx_al && kl == 16) {
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        bins.template select<16, 1>(q * 16) = block_load<int32_t, 16>(irow[q] + kt, overaligned_tag<64>{});
                    }
                } else {
                    simd_mask<16> inr = simd<int, 16>(0, 1) < (int) kl;
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        simd<int32_t, 16> b = 0;
                        b.merge(gather<int32_t, 16>(irow[q] + kt, simd<uint32_t, 16>(0, 4), inr), inr);
                        bins.template select<16, 1>(q * 16) = b;
                    }
                }
                if ((bins == far_bin).all()) {
                    // all far (the distant keys of the full-attention layers): no dependent gathers
                    sc += tex.template replicate_vs_w_hs<8, 1, 16, 0>(0);
                } else {
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        sc.template select<16, 1>(q * 16) +=
                            gather<float, 16>(trow[q], simd<uint32_t, 16>(bins.template select<16, 1>(q * 16)) * 4u);
                    }
                }
            }
            if (!(fl & 1)) {
                simd<float, 8 * 16> mf = mk;
                sc += mf;
                sc.merge(simd<float, 8 * 16>(-INFINITY), mf == -INFINITY);
            }
            // online softmax per query row
            simd<float, 8> mt;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                mt[q] = hmax<float>(simd<float, 16>(sc.template select<16, 1>(q * 16)));
            }
            simd<float, 8> mn = max(M, mt);
            // corr = exp(M - mn), 0 where M is -inf (O and L are still 0 there), 1 where both are -inf
            simd<float, 8> mns = mn;
            mns.merge(simd<float, 8>(0.0f), mn == -INFINITY);
            simd<float, 8> corr = exp(M - mns);
            corr.merge(simd<float, 8>(0.0f), M == -INFINITY);
            simd<float, 8> ls;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const float     m = mns[q];
                simd<float, 16> e = exp(simd<float, 16>(sc.template select<16, 1>(q * 16)) - m);  // exp(-inf) = 0
                sc.template select<16, 1>(q * 16) = e;
                ls[q] = reduce<float>(e, std::plus<>());
            }
            L = L * corr + ls;
            M = mn;
            // O *= corr per row: O chunks are [8 q][8 d]
            // [a770] the running maxima settle after the first keys: skip the 16 multiplies when no row changed
            if (!(corr == 1.0f).all()) {
                simd<float, 64> cr = corr.template replicate_vs_w_hs<8, 1, 8, 0>(0);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    O.template select<64, 1>(c * 64) *= cr;
                }
            }
            // P . V
            simd<sycl::half, 128> ph = sc;  // A: [8 q][16 keys]
            {
                // [a770] V operands two chunks ahead of their dpas (see QK)
                simd<uint32_t, 64> vb[3];
                vb[0] = slm_block_load<uint32_t, 64>(TILE_B + (dh * NC + 0) * 256);
                vb[1] = slm_block_load<uint32_t, 64>(TILE_B + (dh * NC + 1) * 256);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c + 2 < NC) {
                        vb[(c + 2) % 3] = slm_block_load<uint32_t, 64>(TILE_B + (dh * NC + c + 2) * 256);
                    }
                    simd<sycl::half, 128> bv = vb[c % 3].template bit_cast_view<sycl::half>();
                    O.template select<64, 1>(c * 64) =
                        xmx::dpas<8, 8, float, float>(simd<float, 64>(O.template select<64, 1>(c * 64)), bv, ph);
                }
            }
        }
        if (p.n_chunks > 1) {
            // unnormalized partials for the merge
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                if (active && q < nq) {
                    simd<float, DO> row;
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        row.template select<8, 1>(c * 8) = O.template select<8, 1>(c * 64 + q * 8);
                    }
                    float * pp = p.part + (((int64_t) ch * p.n_stream * p.n_q + qq0 + q) * p.H + hh) * (2 + D);
                    simd<float, 2> ml;
                    ml[0] = M[q];
                    ml[1] = L[q];
                    if (dh == 0) {
                        scatter<float, 2>(pp, simd<uint32_t, 2>(0, 4), ml);
                    }
#pragma unroll
                    for (int j = 0; j < DO / 16; ++j) {
                        scatter<float, 16>(pp + 2 + dh * DO + 16 * j, simd<uint32_t, 16>(0, 4), row.template select<16, 1>(16 * j));
                    }
                }
            }
            return;
        }
        // sinks and normalization, store
        simd<float, 8> inv;
        {
            simd<float, 8> l = L, f = 1.0f;
            if (p.sinks) {
                const float    sk  = p.sinks[hh];
                simd<float, 8> ms  = M;
                ms.merge(simd<float, 8>(sk), M == -INFINITY);
                simd<float, 8> big = max(ms, simd<float, 8>(sk));  // the softmax max including the sink
                f = exp(ms - big);
                f.merge(simd<float, 8>(0.0f), M == -INFINITY);
                l = L * f + exp(simd<float, 8>(sk) - big);
            }
            inv = f / l;
            inv.merge(simd<float, 8>(0.0f), l == 0.0f);
        }
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            if (active && q < nq) {
                simd<float, DO> row;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    row.template select<8, 1>(c * 8) = O.template select<8, 1>(c * 64 + q * 8);
                }
                row = row * (float) inv[q];
                float * out = p.dst + ((qq0 + q) * p.H + hh) * p.dst_nb1 + dh * DO;
                block_store<float, DO>(out, row);
            }
        }
    }

    auto get(syclexp::properties_tag) const { return syclexp::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};
// key-tile range per (stream, group of WT*8 query rows): one work-item per (row, 64-key segment)
constexpr int RSEG = 64;

static void inkx_range(dpct::queue_ptr q, const sycl::half * mask, int64_t n_kv, int64_t n_q, int64_t n_stream,
                       int64_t mask_nb1, int64_t mask_nb3, int64_t mask_ne3, int32_t * range, int n_wq) {
    const int n_rng = (int) (n_stream * n_wq);
    q->parallel_for(sycl::range<1>(n_rng), [=](sycl::id<1> i) {
        range[2 * i[0]]     = 0x7fffffff;
        range[2 * i[0] + 1] = 0;
    });
    const int64_t n_seg = (n_kv + RSEG - 1) / RSEG;
    const int64_t rows  = WT * 8;                    // query rows per group
    // work-group: 64 rows x 4 segments of one (stream, group)
    const int64_t n_sq  = (n_seg + 3) / 4;
    sycl::range<3> gr((size_t) n_stream * n_wq, (size_t) n_sq * 4, (size_t) rows);
    sycl::range<3> lr(1, 4, (size_t) rows);
    q->parallel_for(sycl::nd_range<3>(gr, lr), [=](sycl::nd_item<3> it) {
        const int64_t grp = it.get_global_id(0);
        const int64_t is  = grp / n_wq;
        const int64_t row = (grp % n_wq) * rows + it.get_global_id(2);
        const int64_t seg = it.get_global_id(1);
        bool any = false;
        if (row < n_q && seg < n_seg) {
            const sycl::half * mr = mask + row * mask_nb1 + (is % mask_ne3) * mask_nb3 + seg * RSEG;
            const int64_t      nk = n_kv - seg * RSEG < RSEG ? n_kv - seg * RSEG : RSEG;
            if (nk == RSEG) {
                const sycl::vec<uint32_t, 4> * mv = (const sycl::vec<uint32_t, 4> *) mr;
#pragma unroll
                for (int j = 0; j < RSEG / 8; ++j) {
                    const sycl::vec<uint32_t, 4> w = mv[j];
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        // -inf f16 is 0xfc00: any half that is not -inf
                        const uint32_t x = w[c];
                        any |= (x & 0xffffu) != 0xfc00u || (x >> 16) != 0xfc00u;
                    }
                }
            } else {
                for (int64_t j = 0; j < nk; ++j) {
                    any |= (float) mr[j] != -INFINITY;
                }
            }
        }
        const int lo = any ? (int) (seg * RSEG / 16) : 0x7fffffff;
        const int hi = any ? (int) ((seg * RSEG + (n_kv - seg * RSEG < RSEG ? n_kv - seg * RSEG : RSEG) + 15) / 16) : 0;
        const auto g   = it.get_group();
        const int  glo = sycl::reduce_over_group(g, lo, sycl::minimum<int>());
        const int  ghi = sycl::reduce_over_group(g, hi, sycl::maximum<int>());
        if (it.get_local_linear_id() == 0 && ghi > 0) {
            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> rl(range[2 * grp]);
            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> rh(range[2 * grp + 1]);
            rl.fetch_min(glo);
            rh.fetch_max(ghi);
        }
    });
}
// [a770] tile flags per (stream, query block of 8, 16-key tile), one work-item each: 1 the 8 x 16 mask values are all
// zero, 2 the bins are all far_bin, 4 the mask is all -inf. Partial tiles (past n_kv) get no flags.
static void inkx_flags(dpct::queue_ptr q, const inkx_params p, uint8_t * flags) {
    const int64_t n   = p.n_stream * p.n_qb * p.n_tiles;
    const int32_t far = (int32_t) p.n_bins - 1;
    q->parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i   = id[0];
        const int64_t t   = i % p.n_tiles;
        const int64_t sb  = i / p.n_tiles;
        const int64_t qb  = sb % p.n_qb;
        const int64_t is  = sb / p.n_qb;
        const int64_t k0  = t * 16;
        uint8_t       f   = 0;
        if (k0 + 16 <= p.n_kv) {
            bool zero = true, ninf = true, far_all = true;
            const int64_t q0 = qb * 8;
            const int     nq = (int) (p.n_q - q0 < 8 ? p.n_q - q0 : 8);
            for (int r = 0; r < nq; ++r) {
                const sycl::half * mr = p.mask + (is % p.mask_ne3) * p.mask_nb3 + (q0 + r) * p.mask_nb1 + k0;
                const sycl::vec<uint32_t, 4> * mv = (const sycl::vec<uint32_t, 4> *) mr;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const sycl::vec<uint32_t, 4> w = mv[j];
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const uint32_t x = w[c];
                        zero &= (x & 0x7fff7fffu) == 0;
                        ninf &= x == 0xfc00fc00u;
                    }
                }
                const int32_t * ir = p.idx + (is * p.n_q + q0 + r) * p.idx_nb1 + k0;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    far_all &= ir[j] == far;
                }
            }
            f = (zero ? 1 : 0) | (far_all ? 2 : 0) | (ninf ? 4 : 0);
        }
        flags[i] = f;
    });
}

static void inkx_merge(dpct::queue_ptr q, const inkx_params p) {
    const int64_t n_rows = p.n_stream * p.n_q * p.H;
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(n_rows * D), sycl::range<1>(D)), [=](sycl::nd_item<1> it) {
        const int64_t row = it.get_group(0);  // qq*H + hh
        const int     d   = (int) it.get_local_id(0);
        const int     hh  = (int) (row % p.H);
        const int64_t cs  = n_rows * (2 + D);
        float M = -INFINITY;
        for (int c = 0; c < p.n_chunks; ++c) {
            M = sycl::max(M, p.part[c * cs + row * (2 + D)]);
        }
        float sk = 0.0f;
        if (p.sinks) {
            sk = p.sinks[hh];
            M  = sycl::max(M, sk);
        }
        float S = 0.0f, o = 0.0f;
        if (M != -INFINITY) {
            for (int c = 0; c < p.n_chunks; ++c) {
                const float * pp = p.part + c * cs + row * (2 + D);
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
        p.dst[(row / p.H * p.H + hh) * p.dst_nb1 + d] = S == 0.0f ? 0.0f : o / S;
    });
}
}  // namespace

bool ggml_sycl_fattn_ink_xmx(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    static const int mode = getenv("GGML_SYCL_FA_INK_XMX") ? atoi(getenv("GGML_SYCL_FA_INK_XMX")) : 1;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * table = dst->src[6];
    const ggml_tensor * idx   = dst->src[7];
    if (!mode || Q->ne[1] < 16 || K->type != V->type || (K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0) || !mask || Q->ne[0] != D ||
        K->nb[1] % 4 != 0 || V->nb[1] % 4 != 0 || K->nb[2] % 4 != 0 || V->nb[2] % 4 != 0 ||
        ((uintptr_t) K->data % 4) != 0 || ((uintptr_t) V->data % 4) != 0 || Q->nb[1] % 16 != 0 || Q->nb[2] % 16 != 0 ||
        ((uintptr_t) Q->data % 16) != 0 || dst->nb[1] % 16 != 0 || ((uintptr_t) dst->data % 16) != 0 ||
        mask->nb[1] % 32 != 0 || ((uintptr_t) mask->data % 32) != 0 || idx->nb[1] % 4 != 0 ||
        K->ne[1] * K->nb[1] >= ((int64_t) 1 << 32) || V->ne[1] * V->nb[1] >= ((int64_t) 1 << 32)) {
        return false;
    }
    inkx_params p{};
    p.q = (const char *) Q->data; p.k = (const char *) K->data; p.v = (const char *) V->data;
    p.mask = (const sycl::half *) mask->data; p.sinks = sinks ? (const float *) sinks->data : nullptr;
    p.table = (const float *) table->data; p.idx = (const int32_t *) idx->data; p.dst = (float *) dst->data;
    p.n_kv = K->ne[1]; p.n_q = Q->ne[1]; p.n_stream = Q->ne[3]; p.H = Q->ne[2]; p.Hkv = K->ne[2]; p.n_bins = table->ne[0];
    p.nbq1 = Q->nb[1]; p.nbq2 = Q->nb[2]; p.nbq3 = Q->nb[3];
    p.nbk1 = K->nb[1]; p.nbk2 = K->nb[2]; p.nbk3 = K->ne[3] == 1 ? 0 : K->nb[3];
    p.nbv1 = V->nb[1]; p.nbv2 = V->nb[2]; p.nbv3 = V->ne[3] == 1 ? 0 : V->nb[3];
    p.mask_nb1 = mask->nb[1] / 2; p.mask_nb3 = mask->nb[3] / 2; p.mask_ne3 = mask->ne[3];
    p.idx_nb1 = idx->nb[1] / 4; p.dst_nb1 = dst->nb[1] / 4;
    p.idx_al = idx->nb[1] % 64 == 0 && (uintptr_t) idx->data % 64 == 0;
    memcpy(&p.scale, (const float *) dst->op_params + 0, sizeof(float));
    p.n_qb = (int) ((p.n_q + 7) / 8);
    const int    n_wq = (p.n_qb + WT - 1) / WT;
    const size_t n_wg = (size_t) p.n_stream * n_wq * p.H;
    ggml_sycl_pool_alloc<int32_t> range(ctx.pool(), (size_t) 2 * p.n_stream * n_wq);
    inkx_range(ctx.stream(), p.mask, p.n_kv, p.n_q, p.n_stream, p.mask_nb1, p.mask_nb3, p.mask_ne3, range.get(), n_wq);
    p.range = range.get();
    p.dbg = mode;
    p.n_tiles = (p.n_kv + 15) / 16;
    static const bool use_flags = !getenv("GGML_SYCL_FA_INK_FLAGS") || atoi(getenv("GGML_SYCL_FA_INK_FLAGS"));
    ggml_sycl_pool_alloc<uint8_t> flags(ctx.pool());
    if (use_flags && mask->nb[1] % 32 == 0) {
        p.flags = flags.alloc((size_t) p.n_stream * p.n_qb * p.n_tiles);
        inkx_flags(ctx.stream(), p, (uint8_t *) p.flags);
    }
    // split the keys when the grid is too small to hide latency (about 4 threads per XVE)
    static const int64_t target = getenv("GGML_SYCL_FA_INK_XMX_THREADS") ? atoll(getenv("GGML_SYCL_FA_INK_XMX_THREADS")) : 2048;
    const int64_t tiles = (p.n_kv + 15) / 16;
    int64_t       nch   = (target + (int64_t) n_wg * WT - 1) / ((int64_t) n_wg * WT);
    static const int64_t min_tiles = getenv("GGML_SYCL_FA_INK_XMX_MINT") ? atoll(getenv("GGML_SYCL_FA_INK_XMX_MINT")) : 32;
    nch                 = std::max<int64_t>(1, std::min<int64_t>(nch, tiles / min_tiles));
    p.chunk             = (tiles + nch - 1) / nch * 16;
    p.n_chunks          = (int) ((p.n_kv + p.chunk - 1) / p.chunk);
    p.n_wg              = (int64_t) n_wg;
    ggml_sycl_pool_alloc<float> part(ctx.pool());
    if (p.n_chunks > 1) {
        p.part = part.alloc((size_t) p.n_chunks * p.n_stream * p.n_q * p.H * (2 + D));
    }
    const sycl::nd_range<1> nr(sycl::range<1>(n_wg * p.n_chunks * WT), sycl::range<1>(WT));
    // split D (two threads a query block) measured slower: off unless GGML_SYCL_FA_SPLITD=1
    static const bool sd = getenv("GGML_SYCL_FA_SPLITD") && atoi(getenv("GGML_SYCL_FA_SPLITD"));
    const sycl::nd_range<1> nr2(sycl::range<1>(n_wg * p.n_chunks * 2 * WT), sycl::range<1>(2 * WT));
    if (sd && K->type == GGML_TYPE_Q8_0) {
        ctx.stream()->parallel_for(nr2, inkx_kernel<true, true>{ p });
    } else if (sd) {
        ctx.stream()->parallel_for(nr2, inkx_kernel<false, true>{ p });
    } else if (K->type == GGML_TYPE_Q8_0) {
        ctx.stream()->parallel_for(nr, inkx_kernel<true>{ p });
    } else {
        ctx.stream()->parallel_for(nr, inkx_kernel<false>{ p });
    }
    if (p.n_chunks > 1) {
        inkx_merge(ctx.stream(), p);
    }
    return true;
}
