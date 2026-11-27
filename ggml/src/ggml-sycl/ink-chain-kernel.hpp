#pragma once

// [a770] Device side of the Inkling 2 decode chain kernels (ink-chain.cpp): one kernel launch for a whole gap between
// heavy kernels. Work-groups of 8 ESIMD threads; a work-group is one head (or one block of table rows), split over
// its threads, with at most one barrier.
// Written for DG2 as measured in place (GGML_SYCL_CHAIN_PROF):
// - a thread runs ~2 ns per instruction, ~7 ns the first time through code (it is fetched cold), so the time of a
//   role is the instruction count of its longest thread: the work is split so that every thread is short (a barrier
//   is ~0.2 us), and gathers / scatters (~10 instructions of address set-up each) are kept few;
// - a load that misses the cache takes ~1 us and more under load: a thread issues its loads first, all together;
// - nothing is loaded that can be computed: the KV rotation is a Walsh-Hadamard matrix, H128 = H8 (x) H16 is a few
//   adds in registers instead of 64 KB per head;
// - a GRF is 8 floats: 2048 floats is the whole register file.
// Kept free of ggml types so that a stand-alone probe can test and time it.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cmath>
#include <cstdint>

namespace ink_chain {
namespace esimd   = sycl::ext::intel::esimd;
namespace syclexp = sycl::ext::oneapi::experimental;

constexpr int CH_W = 8;  // threads per work-group (one per EU pair of a sub-slice)

constexpr esimd::properties lp{ esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::cached>,
                                esimd::alignment<4> };
constexpr esimd::properties sp{ esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<4> };

ESIMD_INLINE float ch_sqrt(float x) {
    return esimd::sqrt(esimd::simd<float, 1>(x))[0];
}

// sum of the 128 values of v, as a tree
ESIMD_INLINE float ch_sum128(esimd::simd<float, 128> v) {
    using namespace esimd;
    simd<float, 16> q0 = v.template select<16, 1>(0), q1 = v.template select<16, 1>(16), q2 = v.template select<16, 1>(32),
                    q3 = v.template select<16, 1>(48), q4 = v.template select<16, 1>(64), q5 = v.template select<16, 1>(80),
                    q6 = v.template select<16, 1>(96), q7 = v.template select<16, 1>(112);
    q0 = q0 + q1; q2 = q2 + q3; q4 = q4 + q5; q6 = q6 + q7;
    q0 = q0 + q2; q4 = q4 + q6;
    q0 = q0 + q4;
    simd<float, 8> e = q0.template select<8, 1>(0) + q0.template select<8, 1>(8);
    simd<float, 4> f = e.template select<4, 1>(0) + e.template select<4, 1>(4);
    return ((float) f[0] + (float) f[1]) + ((float) f[2] + (float) f[3]);
}
ESIMD_INLINE float ch_sum16(esimd::simd<float, 16> v) {
    using namespace esimd;
    simd<float, 8> e = v.template select<8, 1>(0) + v.template select<8, 1>(8);
    simd<float, 4> f = e.template select<4, 1>(0) + e.template select<4, 1>(4);
    return ((float) f[0] + (float) f[1]) + ((float) f[2] + (float) f[3]);
}

// the Walsh-Hadamard transform of 16 values (Sylvester order, not normalised): 4 passes of x = [even + odd, even - odd]
ESIMD_INLINE esimd::simd<float, 16> ch_fwht16(esimd::simd<float, 16> x) {
    using namespace esimd;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        simd<float, 8> e = x.template select<8, 2>(0);
        simd<float, 8> o = x.template select<8, 2>(1);
        x.template select<8, 1>(0) = e + o;
        x.template select<8, 1>(8) = e - o;
    }
    return x;
}

// The second half of a rotation over 8 blocks of 16 (U: the SLM slots of the 8 threads, 32 floats each, the block
// first): block `blk` of the result. kind 0: no rotation, 1: H8 over the 8 blocks, 2: H4 over the 4 blocks of blk's half
ESIMD_INLINE esimd::simd<float, 16> ch_block(esimd::simd<float, 64> * U, int blk, int kind) {
    using namespace esimd;
    const simd<int, 8> b(0, 1);
    simd<int, 8>       a = b & (kind == 2 ? (blk & 3) : blk);
    a                    = (a ^ (a >> 1) ^ (a >> 2)) & 1;
    simd<float, 8> cf    = 1.0f;
    cf.merge(simd<float, 8>(-1.0f), a != 0);
    cf.merge(simd<float, 8>(0.0f), simd_mask<8>(kind == 2) & ((b >> 2) != (blk >> 2)));
    simd<float, 8> id = 0.0f;
    id.merge(simd<float, 8>(1.0f), b == blk);
    cf.merge(id, simd_mask<8>(kind == 0));
    simd<float, 16> z0 = 0.0f, z1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        z0 = z0 + simd<float, 16>(U[i].template select<16, 1>(0)) * (float) cf[2 * i];
        z1 = z1 + simd<float, 16>(U[i].template select<16, 1>(32)) * (float) cf[2 * i + 1];
    }
    return z0 + z1;
}

// one head (128 channels) of the K or V path of a decode step:
//   x = (cur + conv(past, cur)) * conv_scale and the state store, then K: x * gain / max(|x|, eps), V: x / sqrt(mean(x^2) + eps),
//   the rotation (Hadamard, 128 for K, 64 on each half for V) and the row of the KV cache (q8_0 or f16)
struct kv_par {
    const float *    cur    = nullptr;  // [C]
    const float *    past   = nullptr;  // [3 C], per channel
    const float *    taps   = nullptr;  // [4][C]: w[4c + j] at j C + c
    const float *    dyn    = nullptr;  // [4] per head or null: added to the taps of the head, last tap first
    float *          state  = nullptr;  // [3 C]
    char *           kv     = nullptr;  // KV tensor data
    const uint32_t * idx    = nullptr;  // row index (i64, low dword)
    int32_t          kv_stride = 0;     // bytes per row
    int32_t          C         = 0;
    int32_t          f16       = 0;     // KV rows are f16 (else q8_0)
    int32_t          rot       = 0;     // rotated
    float            conv_scale = 1.0f;
    float            gain       = 1.0f;  // K
    float            eps        = 0.0f;
    int32_t          n          = 0;     // heads (0: no such chain)
};

// one head of the Q path: x = q * w, x * gain / max(|x|, eps), rotation
struct q_par {
    const float * q   = nullptr;  // [128, H]
    const float * w   = nullptr;  // [128, H]
    const float * tau = nullptr;  // [1] or null: one more factor
    float *       dst = nullptr;  // [128, H]
    float         gain = 1.0f, eps = 0.0f;
    int32_t       rot = 0;
    int32_t       n   = 0;        // heads
};

// the relative-position table: R = (r * w) * gain / max(|.|, eps) per column of 16,
// dst[row + drows * c] = sum_k bias[k, row] R[k, c] - sinks[c] (bias rows past rows_a are 0)
struct r_par {
    const float * r      = nullptr;  // [16, 24]
    const float * w      = nullptr;  // [16, 24]
    const float * bias_t = nullptr;  // the bias in blocks of 16 rows, each [k][16], zeros past its last row
    const float * sinks  = nullptr;  // [24]
    const float * tau    = nullptr;  // [1] or null: one more factor of R
    float *       dst    = nullptr;  // [drows, 24]
    float         gain   = 1.0f, eps = 0.0f;
    int32_t       drows  = 0;
    int32_t       n      = 0;        // blocks of 16 rows: ceil(drows / 16)
};

// PROF: clock stamps of thread 0 of the first work-group of each role (and of a state thread) into prof. A stamp is
// taken when the instructions before it have been issued, not when their results are there.
#define CH_STAMP(on, i)                                                                                    \
    do {                                                                                                   \
        if (PROF) {                                                                                        \
            if (on) {                                                                                      \
                scatter<uint64_t, 1>(prof + (i), simd<uint32_t, 1>(0u), simd<uint64_t, 1>(rdtsc()));       \
            }                                                                                              \
        }                                                                                                  \
    } while (0)

// work-groups: K heads, V heads, Q heads, table blocks
template <bool PROF> struct attn_prep_kernel_t {
    kv_par     K, V;
    q_par      Q;
    r_par      R;
    uint64_t * prof = nullptr;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace esimd;
        slm_init<1024>();
        const int                t  = (int) it.get_local_id(0);
        const int                g  = (int) it.get_group(0);
        const int                bq = K.n + V.n, br = bq + Q.n;
        const simd<int, 16>      lane(0, 1);
        const simd<uint32_t, 16> off4(0, 4);
        const simd<uint32_t, 16> off12(0, 12);
        const bool               pk = PROF && g == 0 && t == 0 && K.n > 0, ps = PROF && g == 0 && t == 4 && K.n > 0;
        const bool               pq = PROF && g == bq && t == 0 && Q.n > 0, pr = PROF && g == br && t == 0 && R.n > 0;
        CH_STAMP(pk, 0);
        CH_STAMP(pq, 16);
        CH_STAMP(pr, 32);
        if (g < bq) {
            // every thread: 16 channels up to the first half of the rotation; then threads 0..3 a q8_0 block (32
            // values) each, thread 4 the state
            const bool     isv  = g >= K.n;
            const kv_par & P    = isv ? V : K;
            const int      h    = isv ? g - K.n : g;
            const float *  past = P.past + 384 * h;
            const float *  cur  = P.cur + 128 * h;
            const float *  tp   = P.taps + 128 * h + 16 * t;
            simd<float, 16> w0 = block_load<float, 16>(tp, lp);
            simd<float, 16> w1 = block_load<float, 16>(tp + P.C, lp);
            simd<float, 16> w2 = block_load<float, 16>(tp + 2 * P.C, lp);
            simd<float, 16> w3 = block_load<float, 16>(tp + 3 * P.C, lp);
            simd<float, 16> c  = block_load<float, 16>(cur + 16 * t, lp);
            simd<float, 16> p0 = gather<float, 16>(past + 48 * t, off12);
            simd<float, 16> p1 = gather<float, 16>(past + 48 * t + 1, off12);
            simd<float, 16> p2 = gather<float, 16>(past + 48 * t + 2, off12);
            // what the threads need after the barrier, asked for now: the row, the old state
            const simd<uint32_t, 1> rowv = gather<uint32_t, 1>(P.idx, simd<uint32_t, 1>(0u), simd_mask<1>(t < 4), simd<uint32_t, 1>(0u));
            const simd_mask<1>      m4   = t == 4;
            simd<float, 64>         Pv[5], Cx[2];
#pragma unroll
            for (int i = 0; i < 5; ++i) {
                Pv[i] = block_load<float, 64>(past + 64 * i + 1, m4, simd<float, 64>(0.0f), lp);
            }
            simd<float, 32> Pa = block_load<float, 32>(past + 321, m4, simd<float, 32>(0.0f), lp);  // 321 .. 352 of 384
            simd<float, 16> Pb = block_load<float, 16>(past + 353, m4, simd<float, 16>(0.0f), lp);  // 353 .. 368
            simd<float, 16> Pm = block_load<float, 16>(past + 368, m4, simd<float, 16>(0.0f), lp);  // 368 .. 383
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                Cx[i] = block_load<float, 64>(cur + 64 * i, m4, simd<float, 64>(0.0f), lp);
            }
            simd<float, 4> dy = block_load<float, 4>(P.dyn + 4 * h, simd_mask<1>(P.dyn != nullptr), simd<float, 4>(0.0f), lp);
            simd<float, 16> x = ((p0 * (w0 + (float) dy[3]) + p1 * (w1 + (float) dy[2])) + (p2 * (w2 + (float) dy[1]) + c * (w3 + ((float) dy[0] + 1.0f)))) *
                                P.conv_scale;
            simd<float, 32> slot = 0.0f;
            slot[16]             = ch_sum16(x * x);
            if (P.rot) {
                x = ch_fwht16(x);
            }
            slot.template select<16, 1>(0) = x;
            slm_block_store<float, 32>(128 * t, slot);
            CH_STAMP(pk, 1);
            barrier();
            CH_STAMP(pk, 2);
            CH_STAMP(ps, 48);
            if (t < 4) {
                simd<float, 64> U[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    U[i] = slm_block_load<float, 64>(256 * i);
                }
                const float ss = (((float) U[0][16] + (float) U[0][48]) + ((float) U[1][16] + (float) U[1][48])) +
                                 (((float) U[2][16] + (float) U[2][48]) + ((float) U[3][16] + (float) U[3][48]));
                const float qn = ch_sqrt(ss);
                const float sk = P.gain / (qn > P.eps ? qn : P.eps);
                const float sv = 1.0f / ch_sqrt(ss * (1.0f / 128.0f) + P.eps);
                const float sc = (isv ? sv : sk) * (P.rot ? (isv ? 0.125f : 0.08838834764831845f) : 1.0f);
                const int   kd = P.rot ? (isv ? 2 : 1) : 0;
                simd<float, 32> y = 0.0f;
                y.template select<16, 1>(0)  = ch_block(U, 2 * t, kd) * sc;
                y.template select<16, 1>(16) = ch_block(U, 2 * t + 1, kd) * sc;
                char * rp = P.kv + (uint32_t) rowv[0] * (uint32_t) P.kv_stride;
                if (P.f16) {
                    simd<sycl::half, 32> hv = convert<sycl::half>(y);
                    simd<uint32_t, 16>   ow = hv.template bit_cast_view<uint32_t>();
                    block_store<uint32_t, 16>((uint32_t *) (rp + 256 * h + 64 * t), ow, sp);
                } else {
                    // f16 scale, 32 int8 (rounded half away from zero)
                    const float     amax = hmax<float>(simd<float, 32>(esimd::abs(y)));
                    const float     dd   = amax / 127.0f;
                    const float     id   = dd != 0.0f ? 1.0f / dd : 0.0f;
                    simd<float, 32> s    = y * id;
                    simd<float, 32> hf   = 0.5f;
                    hf.merge(simd<float, 32>(-0.5f), s < 0.0f);
                    simd<int8_t, 32>    qb = convert<int8_t>(convert<int>(s + hf));
                    simd<sycl::half, 1> dh = convert<sycl::half>(simd<float, 1>(dd));
                    simd<uint8_t, 2>    db = dh.template bit_cast_view<uint8_t>();
                    uint8_t *           bp = (uint8_t *) (rp + 136 * h + 34 * t);
                    scatter<uint8_t, 2>(bp, simd<uint32_t, 2>(0u, 1u), db);
                    scatter<int8_t, 32>((int8_t *) (bp + 2), simd<uint32_t, 32>(0u, 1u), qb);
                }
                CH_STAMP(pk, 3);
            } else if (t == 4) {
                // the state: the stored values one float up, then cur into every third place (stores of one thread
                // keep their order)
                float * sd = P.state + 384 * h;
#pragma unroll
                for (int i = 0; i < 5; ++i) {
                    block_store<float, 64>(sd + 64 * i, Pv[i], sp);
                }
                block_store<float, 32>(sd + 320, Pa, sp);
                block_store<float, 16>(sd + 352, Pb, sp);
                simd<float, 16> Pe = 0.0f;
                Pe.template select<15, 1>(0) = Pm.template select<15, 1>(1);
                block_store<float, 16>(sd + 368, Pe, sp);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    scatter<float, 16>(sd + 48 * j + 2, off12, simd<float, 16>(Cx[j / 4].template select<16, 1>(16 * (j % 4))));
                }
                CH_STAMP(ps, 49);
            }
        } else if (g < br) {
            // every thread: 16 channels up to the first half of the rotation, then its block of the result
            const int       h  = g - bq;
            simd<float, 1>  tq = gather<float, 1>(Q.tau, simd<uint32_t, 1>(0u), simd_mask<1>(Q.tau != nullptr), simd<float, 1>(1.0f));
            simd<float, 16> xq = block_load<float, 16>(Q.q + 128 * h + 16 * t, lp);
            simd<float, 16> wq = block_load<float, 16>(Q.w + 128 * h + 16 * t, lp);
            simd<float, 16> x  = xq * wq;
            simd<float, 32> slot = 0.0f;
            slot[16]             = ch_sum16(x * x);
            if (Q.rot) {
                x = ch_fwht16(x);
            }
            slot.template select<16, 1>(0) = x;
            slm_block_store<float, 32>(128 * t, slot);
            CH_STAMP(pq, 17);
            barrier();
            CH_STAMP(pq, 18);
            simd<float, 64> U[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                U[i] = slm_block_load<float, 64>(256 * i);
            }
            const float ss = (((float) U[0][16] + (float) U[0][48]) + ((float) U[1][16] + (float) U[1][48])) +
                             (((float) U[2][16] + (float) U[2][48]) + ((float) U[3][16] + (float) U[3][48]));
            const float qn = ch_sqrt(ss);
            const float sc = Q.gain / (qn > Q.eps ? qn : Q.eps) * (Q.rot ? 0.08838834764831845f : 1.0f) * (float) tq[0];
            block_store<float, 16>(Q.dst + 128 * h + 16 * t, ch_block(U, t, Q.rot ? 1 : 0) * sc, sp);
            CH_STAMP(pq, 19);
        } else if (g < br + R.n) {
            // a block of 16 rows per work-group, 3 columns per thread
            const int       r0 = 16 * (g - br);
            simd<float, 64> A4[4];
            simd<float, 16> Xc[3], Wc[3];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                A4[i] = block_load<float, 64>(R.bias_t + 16 * r0 + 64 * i, lp);
            }
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                Xc[c] = block_load<float, 16>(R.r + 48 * t + 16 * c, lp);
                Wc[c] = block_load<float, 16>(R.w + 48 * t + 16 * c, lp);
            }
            simd<float, 1> tr = gather<float, 1>(R.tau, simd<uint32_t, 1>(0u), simd_mask<1>(R.tau != nullptr), simd<float, 1>(1.0f));
            // sinks[3 t .. 3 t + 2]: 4 floats that end inside the 24
            simd<float, 4> s4 = block_load<float, 4>(R.sinks + 3 * t - (t == 7 ? 1 : 0), lp);
            simd<float, 4> sk = s4;
            sk.template select<3, 1>(0).merge(simd<float, 3>(s4.template select<3, 1>(1)), simd_mask<3>(t == 7));
            float *        op = R.dst + r0 + R.drows * 3 * t;
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                simd<float, 16> x  = Xc[c] * Wc[c];
                const float     qn = ch_sqrt(ch_sum16(x * x));
                const float     sc = R.gain / (qn > R.eps ? qn : R.eps) * (float) tr[0];
                simd<float, 16> a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
                for (int q = 0; q < 16; q += 4) {
                    a0 = a0 + simd<float, 16>(A4[q / 4].template select<16, 1>(0)) * (float) x[q];
                    a1 = a1 + simd<float, 16>(A4[q / 4].template select<16, 1>(16)) * (float) x[q + 1];
                    a2 = a2 + simd<float, 16>(A4[q / 4].template select<16, 1>(32)) * (float) x[q + 2];
                    a3 = a3 + simd<float, 16>(A4[q / 4].template select<16, 1>(48)) * (float) x[q + 3];
                }
                a0 = ((a0 + a1) + (a2 + a3)) * sc - (float) sk[c];
                if (R.drows - r0 >= 16) {
                    block_store<float, 16>(op + R.drows * c, a0, sp);
                } else {
                    scatter<float, 16>(op + R.drows * c, off4, a0, lane < (R.drows - r0));
                }
            }
            CH_STAMP(pr, 33);
        }
    }
    auto get(syclexp::properties_tag) const { return syclexp::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

using attn_prep_kernel = attn_prep_kernel_t<false>;

// ---- the depth mix of a residual stream, with the short convolution before it and the norm after it -------------
//   x     = [resid +] (cur + conv(past, cur)) * conv_scale, the conv state store          (or x read as it is)
//   v     = x / sqrt(mean(x^2) + eps1)
//   a_j   = softmax(sm_scale * [stack_0 . q_j, .., stack_nb-1 . q_j, v . q_j])           for each of the nq queries
//   m_j   = sum a_ji stack_i + a_j,nb v
//   dst_j = norm(m_j) * nw_j,   norm(y) = y / sqrt(mean(y^2) + eps2)                      (tail; else dst_j = m_j)
// One work-group of C / 64 threads (at most 48: more do not get a working barrier on DG2), 64 channels each, two
// barriers for the two reductions over all channels.
struct mix_par {
    const float * cur    = nullptr;  // [C] the convolution's input; null: x is x_in
    const float * past   = nullptr;  // [3 C], per channel
    const float * taps   = nullptr;  // [4][C]
    float *       state  = nullptr;  // [3 C]
    const float * resid  = nullptr;  // [C] or null
    const float * x_in   = nullptr;  // [C]
    float *       x_out  = nullptr;  // [C] or null
    const float * stack  = nullptr;  // [C, nb]
    const float * query  = nullptr;  // [C, nq]
    float *       nc_out = nullptr;  // [C] or null: v
    const float * nw[4]  = { nullptr, nullptr, nullptr, nullptr };  // [C] each (tail)
    float *       dst[4] = { nullptr, nullptr, nullptr, nullptr };  // [C] each, null: not wanted
    float *       dst2   = nullptr;  // up to two more copies of m_0
    float *       dst3   = nullptr;
    int32_t       tail   = 1;
    int32_t       normed = 0;        // x_in is v already
    float         conv_scale = 1.0f, sm_scale = 1.0f, eps1 = 0.0f, eps2 = 0.0f;
    int32_t       C = 0, nb = 0, nq = 1, nt = 0;
    // cur as the expert sum: cur[c] = sum_e mm[e C + c] * scale[ids[e]] * w[e], 8 experts (es_mm null: cur is read)
    const float *   es_mm = nullptr, * es_w = nullptr, * es_scale = nullptr;
    const int32_t * es_ids = nullptr;
};

// SLM (bytes): up to 32 rows of partial sums, one float per thread, at 256 k (see row_xq, row_sq);
// 4 rows for the second reduction at 8192; 192 floats per thread for the window of the convolution at 9216 + 768 t
constexpr int MX_R1 = 0, MX_R2 = 8192, MX_PST = 9216, MX_SLM = 9216 + 768 * 48;

ESIMD_INLINE float ch_sum64(esimd::simd<float, 64> v) {
    using namespace esimd;
    simd<float, 16> a = v.template select<16, 1>(0) + v.template select<16, 1>(16);
    simd<float, 16> b = v.template select<16, 1>(32) + v.template select<16, 1>(48);
    return ch_sum16(a + b);
}

// the sum of the first nt floats (one per thread) of an SLM row
ESIMD_INLINE float ch_rowsum(int off, int nt) {
    using namespace esimd;
    simd<float, 32> a = slm_block_load<float, 32>(off);
    simd<float, 16> b = slm_block_load<float, 16>(off + 128);
    a.merge(simd<float, 32>(0.0f), simd<int, 32>(0, 1) >= nt);
    b.merge(simd<float, 16>(0.0f), simd<int, 16>(32, 1) >= nt);
    simd<float, 16> c = a.template select<16, 1>(0) + a.template select<16, 1>(16);
    return ch_sum16(c + b);
}

// N sums at once, level by level: an instruction is issued when its operands are there and nothing overtakes it, so
// one sum after the other would wait N times for the ~8 dependent steps of a reduction
template <int N> ESIMD_INLINE void ch_sums64(esimd::simd<float, 64> * v, esimd::simd<float, 8> & out, int at) {
    using namespace esimd;
    simd<float, 32> a[N];
    simd<float, 16> b[N];
    simd<float, 8>  c[N];
    simd<float, 4>  d[N];
    simd<float, 2>  e[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        a[i] = v[i].template select<32, 1>(0) + v[i].template select<32, 1>(32);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        b[i] = a[i].template select<16, 1>(0) + a[i].template select<16, 1>(16);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        c[i] = b[i].template select<8, 1>(0) + b[i].template select<8, 1>(8);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        d[i] = c[i].template select<4, 1>(0) + c[i].template select<4, 1>(4);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        e[i] = d[i].template select<2, 1>(0) + d[i].template select<2, 1>(2);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        out[at + i] = (float) e[i][0] + (float) e[i][1];
    }
}

// the sums of the first nt floats of N consecutive SLM rows (256 bytes apart), level by level
template <int N> ESIMD_INLINE void ch_rowsums(int off, int nt, esimd::simd<float, 8> & out) {
    using namespace esimd;
    simd<float, 32> a[N];
    simd<float, 16> b[N];
    simd<float, 8>  c[N];
    simd<float, 4>  d[N];
    simd<float, 2>  e[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        a[i] = slm_block_load<float, 32>(off + 256 * i);
        b[i] = slm_block_load<float, 16>(off + 256 * i + 128);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        a[i].merge(simd<float, 32>(0.0f), simd<int, 32>(0, 1) >= nt);
        b[i].merge(simd<float, 16>(0.0f), simd<int, 16>(32, 1) >= nt);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        b[i] = (a[i].template select<16, 1>(0) + a[i].template select<16, 1>(16)) + b[i];
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        c[i] = b[i].template select<8, 1>(0) + b[i].template select<8, 1>(8);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        d[i] = c[i].template select<4, 1>(0) + c[i].template select<4, 1>(4);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        e[i] = d[i].template select<2, 1>(0) + d[i].template select<2, 1>(2);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        out[i] = (float) e[i][0] + (float) e[i][1];
    }
}

// NQ: 1, or 4 for any number of queries up to 4
template <bool PROF, int NQ> struct mix_kernel_t {
    static constexpr int PW = NQ == 1 ? 8 : 32;  // rows of partial sums: x.x, x.q_j, stack_i.q_j
    static constexpr int row_xq(int j) { return 1 + j; }
    static constexpr int row_sq(int i, int j) { return NQ == 1 ? 2 + i : 8 + 4 * i + j; }
    mix_par    M;
    uint64_t * prof = nullptr;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace esimd;
        slm_init<MX_SLM>();
        const int                t    = (int) it.get_local_id(0);
        const int                c0   = 64 * t;
        const bool               conv = M.cur != nullptr;
        const bool               p0   = PROF && t == 0;
        const simd<uint32_t, 16> off12(0, 12);
        CH_STAMP(p0, 0);
        simd<float, 64> q[NQ], nw[NQ], st[4];
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
            q[j]  = block_load<float, 64>(M.query + j * M.C + c0, simd_mask<1>(j < M.nq), simd<float, 64>(0.0f), lp);
            nw[j] = block_load<float, 64>(M.nw[j] + c0, simd_mask<1>(M.tail != 0 && j < M.nq), simd<float, 64>(0.0f), lp);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            st[j] = block_load<float, 64>(M.stack + j * M.C + c0, simd_mask<1>(j < M.nb), simd<float, 64>(0.0f), lp);
        }
        simd<float, 64>  x  = 0.0f, cu = 0.0f;
        simd<float, 208> PA = 0.0f;  // the old window of the 64 channels (192 floats) and a pad
        if (conv) {
            simd<float, 64> W[4];
            if (M.es_mm) {
                const simd<int32_t, 8> id8 = block_load<int32_t, 8>(M.es_ids, lp);
                const simd<float, 8>   w8  = block_load<float, 8>(M.es_w, lp);
                simd<float, 64>        E[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    E[e] = block_load<float, 64>(M.es_mm + e * M.C + c0, lp);
                }
                const simd<float, 8> s8 = gather<float, 8>(M.es_scale, simd<uint32_t, 8>(id8) * 4u);
                const simd<float, 8> f8 = s8 * w8;
                cu = ((E[0] * (float) f8[0] + E[1] * (float) f8[1]) + (E[2] * (float) f8[2] + E[3] * (float) f8[3])) +
                     ((E[4] * (float) f8[4] + E[5] * (float) f8[5]) + (E[6] * (float) f8[6] + E[7] * (float) f8[7]));
            } else {
                cu = block_load<float, 64>(M.cur + c0, lp);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                W[j] = block_load<float, 64>(M.taps + j * M.C + c0, lp);
            }
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                PA.template select<64, 1>(64 * i) = block_load<float, 64>(M.past + 3 * c0 + 64 * i, lp);
            }
            simd<float, 64> rs = block_load<float, 64>(M.resid + c0, simd_mask<1>(M.resid != nullptr), simd<float, 64>(0.0f), lp);
            // the three stored values of a channel are consecutive floats: split through SLM (a gather from memory
            // costs ~10 instructions of address set-up)
            const int pb = MX_PST + 768 * t;
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                slm_block_store<float, 64>(pb + 256 * i, simd<float, 64>(PA.template select<64, 1>(64 * i)));
            }
            simd<float, 64> p[3] = { simd<float, 64>(0.0f), simd<float, 64>(0.0f), simd<float, 64>(0.0f) };
#pragma unroll
            for (int j = 0; j < 3; ++j) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    p[j].template select<16, 1>(16 * k) = slm_gather<float, 16>(off12 + (uint32_t) (pb + 192 * k + 4 * j));
                }
            }
            x = ((p[0] * W[0] + p[1] * W[1]) + (p[2] * W[2] + cu * (W[3] + 1.0f))) * M.conv_scale + rs;
            block_store<float, 64>(M.x_out + c0, x, simd_mask<1>(M.x_out != nullptr), sp);
        } else {
            x = block_load<float, 64>(M.x_in + c0, lp);
        }
        simd<float, PW> pv = 0.0f;
        if constexpr (NQ == 1) {
            // rows 0 x.x, 1 x.q, 2 + i stack_i.q
            simd<float, 64> pr[6];
            pr[0] = x * x;
            pr[1] = x * q[0];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                pr[2 + i] = st[i] * q[0];
            }
            ch_sums64<6>(pr, pv, 0);
        } else {
        pv[0] = ch_sum64(x * x);
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
            if (NQ == 1 || j < M.nq) {
                pv[row_xq(j)] = ch_sum64(x * q[j]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (NQ == 1 || i < M.nb) {
                        pv[row_sq(i, j)] = ch_sum64(st[i] * q[j]);
                    }
                }
            }
        }
        }
        slm_scatter<float, PW>(simd<uint32_t, PW>(0u, 256u) + (uint32_t) (MX_R1 + 4 * t), pv);
        CH_STAMP(p0, 1);
        barrier();
        CH_STAMP(p0, 2);
        simd<float, 8> RS = 0.0f;
        if constexpr (NQ == 1) {
            ch_rowsums<6>(MX_R1, M.nt, RS);
        } else {
            RS[0] = ch_rowsum(MX_R1, M.nt);
        }
        const float     inv1 = M.normed ? 1.0f : 1.0f / ch_sqrt((float) RS[0] / (float) M.C + M.eps1);
        simd<float, 64> mx[NQ];
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
            mx[j] = 0.0f;
            if (NQ == 1 || j < M.nq) {
                simd<float, 8> z = 0.0f;
                if constexpr (NQ == 1) {
                    z.template select<5, 1>(0) = RS.template select<5, 1>(1);
                    z[0]                       = (float) z[0] * inv1;
                } else {
                z[0] = ch_rowsum(MX_R1 + 256 * row_xq(j), M.nt) * inv1;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (NQ == 1 || i < M.nb) {
                        z[1 + i] = ch_rowsum(MX_R1 + 256 * row_sq(i, j), M.nt);
                    }
                }
                }
                z = z * M.sm_scale;
                z.merge(simd<float, 8>(-1e30f), simd<int, 8>(0, 1) > M.nb);
                const float    zm = hmax<float>(z);
                simd<float, 8> e  = esimd::exp(simd<float, 8>(z - zm));
                simd<float, 4> e4 = e.template select<4, 1>(0) + e.template select<4, 1>(4);
                const float    es = ((float) e4[0] + (float) e4[1]) + ((float) e4[2] + (float) e4[3]);
                simd<float, 8> a  = e * (1.0f / es);
                mx[j] = (x * ((float) a[0] * inv1) + st[0] * (float) a[1]) + (st[1] * (float) a[2] + st[2] * (float) a[3]) + st[3] * (float) a[4];
            }
        }
        block_store<float, 64>(M.nc_out + c0, x * inv1, simd_mask<1>(M.nc_out != nullptr), sp);
        if (M.tail) {
            simd<float, 4> p2 = 0.0f;
#pragma unroll
            for (int j = 0; j < NQ; ++j) {
                if (NQ == 1 || j < M.nq) {
                    p2[j] = ch_sum64(mx[j] * mx[j]);
                }
            }
            slm_scatter<float, 4>(simd<uint32_t, 4>(0u, 256u) + (uint32_t) (MX_R2 + 4 * t), p2, simd<int, 4>(0, 1) < NQ);
            CH_STAMP(p0, 3);
            barrier();
            CH_STAMP(p0, 4);
#pragma unroll
            for (int j = 0; j < NQ; ++j) {
                if (NQ == 1 || j < M.nq) {
                    const float inv2 = 1.0f / ch_sqrt(ch_rowsum(MX_R2 + 256 * j, M.nt) / (float) M.C + M.eps2);
                    block_store<float, 64>(M.dst[j] + c0, mx[j] * nw[j] * inv2, simd_mask<1>(M.dst[j] != nullptr), sp);
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < NQ; ++j) {
                block_store<float, 64>(M.dst[j] + c0, mx[j], simd_mask<1>(M.dst[j] != nullptr), sp);
            }
            block_store<float, 64>(M.dst2 + c0, mx[0], simd_mask<1>(M.dst2 != nullptr), sp);
            block_store<float, 64>(M.dst3 + c0, mx[0], simd_mask<1>(M.dst3 != nullptr), sp);
        }
        if (conv) {
            // the state: the stored values one float up, then cur into every third place (stores of one thread keep
            // their order)
            float * sd = M.state + 3 * c0;
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                block_store<float, 64>(sd + 64 * i, simd<float, 64>(PA.template select<64, 1>(64 * i + 1)), sp);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                scatter<float, 16>(sd + 48 * k + 2, off12, simd<float, 16>(cu.template select<16, 1>(16 * k)));
            }
        }
        CH_STAMP(p0, 5);
    }
    auto get(syclexp::properties_tag) const { return syclexp::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};
// ---- decode flash attention with the indexed bias, the rotation back and the gate ---------------------------------
//   s_j   = scale q_h . K_j + mask_j + table[bins_j, h],   out_h = sum_j exp(s_j) V_j / (sum_j exp(s_j) + exp(sink_h))
//   dst_h = [H64 on each half of] out_h [* sigmoid(gate_h)]
// One work-group per (block of 256 keys, KV head): 32 threads of 8 keys each, the 3 query heads of the KV head share
// the K/V rows. A thread looks at the mask first (a block that is not visible costs nothing more), then the 8 rows
// of K and of V go through a loop, so that the code stays hot. After the barrier 24 threads (query head x 16
// values) merge the 32 partial softmaxes. With one block that is the result; with several each block leaves
// (max, sum, 128 values) per query head in `part` and fa_merge_kernel_t finishes.
struct fa_par {
    const float *    q      = nullptr;  // [128, H]
    const char *     k      = nullptr;  // rows of H / 3 heads: head g of row j at j nbk1 + g nbk2
    const char *     v      = nullptr;
    const uint32_t * mask   = nullptr;  // f16 [n_kv] or null
    const float *    table  = nullptr;  // [n_bins, H]
    const int32_t *  idx    = nullptr;  // [n_kv]
    const float *    sinks  = nullptr;  // [H] or null
    const float *    gate   = nullptr;  // [128, H] or null
    float *          dst    = nullptr;  // [128, H]
    float *          part   = nullptr;  // [n_blk][H][FA_PART] with several blocks
    int32_t          n_kv = 0, n_blk = 1, n_bins = 0, rows = 8;
    int32_t          nbk1 = 0, nbk2 = 0, nbv1 = 0, nbv2 = 0;
    int32_t          unrot = 0;
    int32_t          wide  = 0;        // 256 bytes may be read at every row of every head
    float            scale = 1.0f;
    int32_t          Hkv = 0;
};

// SLM (bytes): per thread 3 x 128 values, then 4 max and 4 sums; 24 blocks of 16 for the rotation
constexpr int FA_SLOT = 1600, FA_ML = 1536, FA_T = 32, FA_U = FA_SLOT * FA_T, FA_SLM = FA_U + 24 * 64;
// a block's partial for a query head (floats): max, sum, 6 unused, 128 values
constexpr int FA_PART = 136;

// one K/V row of 128 values: f16 (64 dwords) or q8_0 (4 blocks of [d f16][32 x int8] = 34 dwords)
template <bool Q8> constexpr int FA_ROW = Q8 ? 34 : 64;

// wide: 64 dwords may be read at r (one message instead of two for a q8_0 row)
template <bool Q8> ESIMD_INLINE esimd::simd<uint32_t, FA_ROW<Q8>> fa_raw(const char * r, bool wide) {
    using namespace esimd;
    if constexpr (Q8) {
        simd<uint32_t, 34> w;
        if (wide) {
            simd<uint32_t, 64> x = block_load<uint32_t, 64>((const uint32_t *) r, lp);
            w                    = x.template select<34, 1>(0);
        } else {
            w.template select<32, 1>(0) = block_load<uint32_t, 32>((const uint32_t *) r, lp);
            w.template select<2, 1>(32) = block_load<uint32_t, 2>((const uint32_t *) r + 32, lp);
        }
        return w;
    } else {
        return block_load<uint32_t, 64>((const uint32_t *) r, lp);
    }
}

template <bool Q8> ESIMD_INLINE esimd::simd<float, 128> fa_deq(esimd::simd<uint32_t, FA_ROW<Q8>> w) {
    using namespace esimd;
    if constexpr (Q8) {
        auto             b = w.template bit_cast_view<int8_t>();
        auto             h = w.template bit_cast_view<sycl::half>();
        simd<float, 128> out;
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const float     d = (float) (sycl::half) h[17 * blk];
            simd<float, 32> v = b.template select<32, 1>(34 * blk + 2);
            out.template select<32, 1>(32 * blk) = v * d;
        }
        return out;
    } else {
        simd<sycl::half, 128> hv = w.template bit_cast_view<sycl::half>();
        return simd<float, 128>(hv);
    }
}

// the rotation back of the 16 values y of thread t (block t % 8 of a head), through SLM at `at`: every thread of the
// work-group calls it
ESIMD_INLINE esimd::simd<float, 16> fa_unrot(esimd::simd<float, 16> y, int t, bool on, int at) {
    using namespace esimd;
    if (on) {
        slm_block_store<float, 16>(at + 64 * t, ch_fwht16(y));
    }
    barrier();
    // the 4 blocks of this half: H4 over them
    simd<float, 64>    Y  = slm_block_load<float, 64>(at + 256 * (t >> 2), simd_mask<1>(on), simd<float, 64>(0.0f));
    const simd<int, 4> bi(0, 1);
    simd<int, 4>       pa = bi & (t & 3);
    pa                    = (pa ^ (pa >> 1)) & 1;
    simd<float, 4> cf     = 0.125f;
    cf.merge(simd<float, 4>(-0.125f), pa != 0);
    return (simd<float, 16>(Y.template select<16, 1>(0)) * (float) cf[0] + simd<float, 16>(Y.template select<16, 1>(16)) * (float) cf[1]) +
           (simd<float, 16>(Y.template select<16, 1>(32)) * (float) cf[2] + simd<float, 16>(Y.template select<16, 1>(48)) * (float) cf[3]);
}

// nd_range<2>({n_blk, Hkv * FA_T}, {1, FA_T})
template <bool PROF, bool Q8> struct fa_kernel_t {
    fa_par     F;
    uint64_t * prof = nullptr;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        using namespace esimd;
        constexpr int RW = FA_ROW<Q8>;
        slm_init<FA_SLM>();
        const int          t   = (int) it.get_local_id(1);
        const int          g   = (int) it.get_group(1);
        const int          blk = (int) it.get_group(0);
        const bool         p0  = PROF && t == 0 && g == 0 && blk == 0;
        const bool         fin = F.part == nullptr;
        const simd<int, 8> lane(0, 1);
        CH_STAMP(p0, 0);
        // threads 0 .. 23 after the barrier: query head t / 8 of this KV head, values 16 (t % 8) ..; what they read
        // from memory then is asked for now
        const int       h2 = t >> 3, b2 = t & 7, hq = 3 * g + h2;
        const bool      w  = t < 24;
        simd<float, 16> gt = block_load<float, 16>(F.gate + 128 * hq + 16 * b2, simd_mask<1>(w && fin && F.gate != nullptr), simd<float, 16>(0.0f), lp);
        simd<float, 1>  sv = gather<float, 1>(F.sinks + hq, simd<uint32_t, 1>(0u), simd_mask<1>(w && fin && F.sinks != nullptr), simd<float, 1>(-INFINITY));
        {
            const int          k0 = 256 * blk + 8 * t;
            const int          nk = F.n_kv - k0 < 8 ? F.n_kv - k0 : 8;
            const simd_mask<8> in = lane < nk;
            simd<float, 128>   O[3];
#pragma unroll
            for (int h = 0; h < 3; ++h) {
                O[h] = 0.0f;
            }
            simd<float, 4>      M  = -INFINITY, L = 0.0f;
            simd<uint32_t, 4>   mw = block_load<uint32_t, 4>(F.mask + (k0 >> 1), simd_mask<1>(nk > 0 && F.mask != nullptr), simd<uint32_t, 4>(0u), lp);
            simd<sycl::half, 8> mh = mw.template bit_cast_view<sycl::half>();
            simd<float, 8>      mk = mh;
            mk.merge(simd<float, 8>(-INFINITY), !in);
            if ((mk > -INFINITY).any()) {
                const char *     kb = F.k + g * F.nbk2;
                const char *     vb = F.v + g * F.nbv2;
                simd<float, 128> Q[3];
#pragma unroll
                for (int h = 0; h < 3; ++h) {
                    simd<float, 128> qv;
                    qv.template select<64, 1>(0)  = block_load<float, 64>(F.q + 128 * (3 * g + h), lp);
                    qv.template select<64, 1>(64) = block_load<float, 64>(F.q + 128 * (3 * g + h) + 64, lp);
                    Q[h] = qv * F.scale;
                }
                simd<uint32_t, 8 * RW> raw = 0u, rav = 0u;
                simd<int32_t, 8>       bins = block_load<int32_t, 8>(F.idx + k0, lp);
                bins.merge(simd<int32_t, 8>(0), !in);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int jj = j < nk ? j : nk - 1;
                    raw.template select<RW, 1>(j * RW) = fa_raw<Q8>(kb + (k0 + jj) * F.nbk1, F.wide != 0);
                    if constexpr (Q8) {  // the V rows now too (f16 rows: no room for both)
                        rav.template select<RW, 1>(j * RW) = fa_raw<Q8>(vb + (k0 + jj) * F.nbv1, F.wide != 0);
                    }
                }
                simd<float, 8> bias[3], sc[3];
#pragma unroll
                for (int h = 0; h < 3; ++h) {
                    bias[h] = gather<float, 8>(F.table + (3 * g + h) * F.n_bins, simd<uint32_t, 8>(bins) * 4u);
                    sc[h]   = 0.0f;
                }
                // the 8 rows one after the other: row j ends in lane j
                for (int j = 0; j < F.rows; ++j) {
                    simd<float, 128> kf = fa_deq<Q8>(raw.template select<RW, 1>(0));
                    // the three dot products level by level: an instruction is issued when its operands are there,
                    // and nothing overtakes it, so one head after the other would wait three times
                    simd<float, 128> pr[3];
                    simd<float, 64>  s1[3];
                    simd<float, 32>  s2[3];
                    simd<float, 16>  s3[3];
                    simd<float, 8>   s4[3];
                    simd<float, 4>   s5[3];
                    simd<float, 2>   s6[3];
#pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        pr[h] = kf * Q[h];
                    }
#pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        s1[h] = pr[h].template select<64, 1>(0) + pr[h].template select<64, 1>(64);
                    }
#pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        s2[h] = s1[h].template select<32, 1>(0) + s1[h].template select<32, 1>(32);
                    }
#pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        s3[h] = s2[h].template select<16, 1>(0) + s2[h].template select<16, 1>(16);
                    }
#pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        s4[h] = s3[h].template select<8, 1>(0) + s3[h].template select<8, 1>(8);
                    }
#pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        s5[h] = s4[h].template select<4, 1>(0) + s4[h].template select<4, 1>(4);
                    }
#pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        s6[h] = s5[h].template select<2, 1>(0) + s5[h].template select<2, 1>(2);
                    }
#pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        simd<float, 7> sh = sc[h].template select<7, 1>(1);
                        sc[h].template select<7, 1>(0) = sh;
                        sc[h][7]                       = (float) s6[h][0] + (float) s6[h][1];
                    }
                    simd<uint32_t, 7 * RW> rs = raw.template select<7 * RW, 1>(RW);
                    raw.template select<7 * RW, 1>(0) = rs;
                }
                CH_STAMP(p0 && (float) sc[0][7] == (float) sc[0][7], 8);
                simd<float, 8> pw[3];
#pragma unroll
                for (int h = 0; h < 3; ++h) {
                    simd<float, 8> s = sc[h] + mk + bias[h];
                    s.merge(simd<float, 8>(-INFINITY), mk == -INFINITY);
                    const float    mt = hmax<float>(s);  // finite: a key of the batch is visible
                    simd<float, 8> e  = esimd::exp(simd<float, 8>(s - mt));
                    e.merge(simd<float, 8>(0.0f), s == -INFINITY);
                    simd<float, 4> e4 = e.template select<4, 1>(0) + e.template select<4, 1>(4);
                    L[h]  = ((float) e4[0] + (float) e4[1]) + ((float) e4[2] + (float) e4[3]);
                    M[h]  = mt;
                    pw[h] = e;
                }
                CH_STAMP(p0 && (float) L[2] == (float) L[2], 9);
                simd<uint32_t, 8 * RW> & rv = Q8 ? rav : raw;
                if constexpr (!Q8) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int jj = j < nk ? j : nk - 1;
                        raw.template select<RW, 1>(j * RW) = fa_raw<Q8>(vb + (k0 + jj) * F.nbv1, false);
                    }
                }
                for (int j = 0; j < F.rows; ++j) {
                    simd<float, 128> vf = fa_deq<Q8>(rv.template select<RW, 1>(0));
#pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        O[h] = O[h] + vf * (float) pw[h][0];
                        simd<float, 7> sh = pw[h].template select<7, 1>(1);
                        pw[h].template select<7, 1>(0) = sh;
                    }
                    simd<uint32_t, 7 * RW> rs = rv.template select<7 * RW, 1>(RW);
                    rv.template select<7 * RW, 1>(0) = rs;
                }
            }
            CH_STAMP(p0 && (float) O[2][127] == (float) O[2][127], 10);
            const int slot = FA_SLOT * t;
#pragma unroll
            for (int h = 0; h < 3; ++h) {
                slm_block_store<float, 64>(slot + 512 * h, simd<float, 64>(O[h].template select<64, 1>(0)));
                slm_block_store<float, 64>(slot + 512 * h + 256, simd<float, 64>(O[h].template select<64, 1>(64)));
            }
            simd<float, 8> ml = 0.0f;
            ml.template select<4, 1>(0) = M;
            ml.template select<4, 1>(4) = L;
            slm_block_store<float, 8>(slot + FA_ML, ml);
        }
        CH_STAMP(p0, 1);
        barrier();
        CH_STAMP(p0, 2);
        const int       h = h2, b = b2;
        simd<float, 16> y = 0.0f;
        float           Mx = -INFINITY, S = 0.0f;
        if (w) {
            const simd<uint32_t, 32> so(0u, (uint32_t) FA_SLOT);
            simd<float, 32> Mv = slm_gather<float, 32>(so + (uint32_t) (FA_ML + 4 * h));
            simd<float, 32> Lv = slm_gather<float, 32>(so + (uint32_t) (FA_ML + 16 + 4 * h));
            const float     sk = sv[0];
            const float     mm = hmax<float>(Mv);
            Mx                 = mm > sk ? mm : sk;
            simd<float, 32> wv = esimd::exp(simd<float, 32>(Mv - Mx));
            wv.merge(simd<float, 32>(0.0f), Mv == -INFINITY);
            simd<float, 32> lw  = Lv * wv;
            simd<float, 16> l16 = lw.template select<16, 1>(0) + lw.template select<16, 1>(16);
            const float     es  = sk == -INFINITY ? 0.0f : esimd::exp(simd<float, 1>(sk - Mx))[0];
            S                   = ch_sum16(l16) + es;
            CH_STAMP(p0 && S == S, 6);
            simd<float, 16> a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            const int       po = 512 * h + 64 * b;
#pragma unroll
            for (int c = 0; c < FA_T; c += 4) {
                a0 = a0 + slm_block_load<float, 16>(FA_SLOT * c + po) * (float) wv[c];
                a1 = a1 + slm_block_load<float, 16>(FA_SLOT * (c + 1) + po) * (float) wv[c + 1];
                a2 = a2 + slm_block_load<float, 16>(FA_SLOT * (c + 2) + po) * (float) wv[c + 2];
                a3 = a3 + slm_block_load<float, 16>(FA_SLOT * (c + 3) + po) * (float) wv[c + 3];
            }
            y = (a0 + a1) + (a2 + a3);
            CH_STAMP(p0 && (float) y[0] == (float) y[0], 7);
        }
        if (!fin) {
            // this block's partial: the values, and by the first thread of the head max and sum
            if (w) {
                float * pp = F.part + (blk * (3 * F.Hkv) + hq) * FA_PART;
                block_store<float, 16>(pp + 8 + 16 * b, y, sp);
                simd<float, 2> ms = 0.0f;
                ms[0]             = Mx;
                ms[1]             = S;
                block_store<float, 2>(pp, ms, simd_mask<1>(b == 0), sp);
            }
            return;
        }
        y = y * (S == 0.0f ? 0.0f : 1.0f / S);
        if (F.unrot) {
            CH_STAMP(p0, 3);
            y = fa_unrot(y, t < 24 ? t : 0, w, FA_U);
            CH_STAMP(p0, 4);
        }
        if (w) {
            if (F.gate != nullptr) {
                y = y / (1.0f + esimd::exp(simd<float, 16>(-gt)));
            }
            block_store<float, 16>(F.dst + 128 * hq + 16 * b, y, sp);
        }
        CH_STAMP(p0, 5);
    }
    auto get(syclexp::properties_tag) const { return syclexp::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// The partials of the blocks into the result: one work-group of 8 threads per query head, 16 values per thread;
// 16 blocks per pass.
struct fa_merge_kernel {
    fa_par F;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace esimd;
        slm_init<512>();
        const int                t   = (int) it.get_local_id(0);
        const int                hq  = (int) it.get_group(0);
        const int                H   = 3 * F.Hkv;
        const simd<int, 16>      lane(0, 1);
        const uint32_t           bst = (uint32_t) (H * FA_PART * 4);  // bytes from a block's partial to the next
        const float *            p0  = F.part + hq * FA_PART;
        simd<float, 16> gt = block_load<float, 16>(F.gate + 128 * hq + 16 * t, simd_mask<1>(F.gate != nullptr), simd<float, 16>(0.0f), lp);
        const float     sk = gather<float, 1>(F.sinks + hq, simd<uint32_t, 1>(0u), simd_mask<1>(F.sinks != nullptr), simd<float, 1>(-INFINITY))[0];
        float           Mx = sk;
        for (int b0 = 0; b0 < F.n_blk; b0 += 16) {
            simd<float, 16> Mv = gather<float, 16>(p0 + b0 * (H * FA_PART), simd<uint32_t, 16>(0u, bst), lane < F.n_blk - b0, simd<float, 16>(-INFINITY));
            const float     mm = hmax<float>(Mv);
            Mx                 = mm > Mx ? mm : Mx;
        }
        float           S = sk == -INFINITY ? 0.0f : esimd::exp(simd<float, 1>(sk - Mx))[0];
        simd<float, 16> a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b0 = 0; b0 < F.n_blk; b0 += 16) {
            const float *       pb = p0 + b0 * (H * FA_PART);
            const simd_mask<16> in = lane < F.n_blk - b0;
            simd<float, 16> Mv = gather<float, 16>(pb, simd<uint32_t, 16>(0u, bst), in, simd<float, 16>(-INFINITY));
            simd<float, 16> Lv = gather<float, 16>(pb + 1, simd<uint32_t, 16>(0u, bst), in, simd<float, 16>(0.0f));
            simd<float, 16> wv = esimd::exp(simd<float, 16>(Mv - Mx));
            wv.merge(simd<float, 16>(0.0f), Mv == -INFINITY);
            S += ch_sum16(Lv * wv);
#pragma unroll
            for (int c = 0; c < 16; c += 4) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    simd<float, 16> o = block_load<float, 16>(pb + (c + u) * (H * FA_PART) + 8 + 16 * t, simd_mask<1>(c + u < F.n_blk - b0),
                                                              simd<float, 16>(0.0f), lp);
                    (u == 0 ? a0 : u == 1 ? a1 : u == 2 ? a2 : a3) += o * (float) wv[c + u];
                }
            }
        }
        simd<float, 16> y = ((a0 + a1) + (a2 + a3)) * (S == 0.0f ? 0.0f : 1.0f / S);
        if (F.unrot) {
            y = fa_unrot(y, t, true, 0);
        }
        if (F.gate != nullptr) {
            y = y / (1.0f + esimd::exp(simd<float, 16>(-gt)));
        }
        block_store<float, 16>(F.dst + 128 * hq + 16 * t, y, sp);
    }
    auto get(syclexp::properties_tag) const { return syclexp::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// ---- loop controls (inkling2 graph::control), up to 4 of a layer at once, each with the norm that follows ----------
//   g[r]   = down[r] . [cur / rms(cur); msg / rms(msg)]                          (R = 64 rows of 2 E floats)
//   out[d] = cur[d] - tanh(forget[d] . g) cur[d] + tanh(gain[d] . g) msg[d]      (2 x [R, E])
//   dst[d] = out[d] / rms(out) * nw[d]
// 2.4 MB of f32 weights per control: three kernels, every thread issues all its loads first.
constexpr int CT_E = 2304, CT_R = 64;
constexpr int CT_S = 8;                 // threads per row of down
constexpr int CT_L = CT_E / CT_S;       // 288 dims each: 4 loads of 64 and one of 32
struct ctl_par {
    const float * cur[4] = {}, * msg[4] = {};
    const float * wd[4] = {}, * wf[4] = {}, * wg[4] = {}, * nw[4] = {};
    float *       part[4] = {};  // [2 R + 16]: down . cur per row, down . msg per row, sum(cur^2), sum(msg^2)
    float *       out[4] = {}, * dst[4] = {};
    float         eps[4] = {}, neps[4] = {};
    int32_t       n = 0;
};
template <typename T> ESIMD_INLINE T ct_pick(const T * a, int c) {
    T v = a[0];
    v   = c == 1 ? a[1] : v;
    v   = c == 2 ? a[2] : v;
    v   = c == 3 ? a[3] : v;
    return v;
}
// N sums of 64 at once, level by level (see ch_sums64)
template <int N> ESIMD_INLINE esimd::simd<float, N> ct_sums(esimd::simd<float, 64> * v) {
    using namespace esimd;
    simd<float, 32> a[N];
    simd<float, 16> b[N];
    simd<float, 8>  c[N];
    simd<float, 4>  d[N];
    simd<float, 2>  e[N];
    simd<float, N>  out;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        a[i] = v[i].template select<32, 1>(0) + v[i].template select<32, 1>(32);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        b[i] = a[i].template select<16, 1>(0) + a[i].template select<16, 1>(16);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        c[i] = b[i].template select<8, 1>(0) + b[i].template select<8, 1>(8);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        d[i] = c[i].template select<4, 1>(0) + c[i].template select<4, 1>(4);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        e[i] = d[i].template select<2, 1>(0) + d[i].template select<2, 1>(2);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        out[i] = (float) e[i][0] + (float) e[i][1];
    }
    return out;
}

// k1: one work-group of CT_S threads per (control, row of down)
struct ctl_down_kernel {
    ctl_par P;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace esimd;
        slm_init<256>();
        const int     wgi = (int) it.get_group(0);
        const int     s   = (int) it.get_local_id(0);
        const int     c   = wgi / CT_R, r = wgi % CT_R;
        const float * cu  = ct_pick(P.cur, c) + s * CT_L;
        const float * ms  = ct_pick(P.msg, c) + s * CT_L;
        const float * w   = ct_pick(P.wd, c) + r * (2 * CT_E) + s * CT_L;
        float *       pt  = ct_pick(P.part, c);
        simd<float, 64> a[4], b[4], wc[4], wm[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            wc[i] = block_load<float, 64>(w + 64 * i, lp);
            wm[i] = block_load<float, 64>(w + CT_E + 64 * i, lp);
            a[i]  = block_load<float, 64>(cu + 64 * i, lp);
            b[i]  = block_load<float, 64>(ms + 64 * i, lp);
        }
        simd<float, 32> wc4 = block_load<float, 32>(w + 256, lp), wm4 = block_load<float, 32>(w + CT_E + 256, lp);
        simd<float, 32> a4 = block_load<float, 32>(cu + 256, lp), b4 = block_load<float, 32>(ms + 256, lp);
        simd<float, 64> v[4];
        v[0]                          = (a[0] * wc[0] + a[1] * wc[1]) + (a[2] * wc[2] + a[3] * wc[3]);
        v[1]                          = (b[0] * wm[0] + b[1] * wm[1]) + (b[2] * wm[2] + b[3] * wm[3]);
        v[0].template select<32, 1>(0) += a4 * wc4;
        v[1].template select<32, 1>(0) += b4 * wm4;
        simd<float, 4> o = 0.0f;
        if (r == 0) {
            v[2]                          = (a[0] * a[0] + a[1] * a[1]) + (a[2] * a[2] + a[3] * a[3]);
            v[3]                          = (b[0] * b[0] + b[1] * b[1]) + (b[2] * b[2] + b[3] * b[3]);
            v[2].template select<32, 1>(0) += a4 * a4;
            v[3].template select<32, 1>(0) += b4 * b4;
            o = ct_sums<4>(v);
        } else {
            o.template select<2, 1>(0) = ct_sums<2>(v);
        }
        slm_block_store<float, 4>(16 * s, o);
        barrier();
        if (s == 0) {
            simd<float, 32> q = slm_block_load<float, 32>(0);
            simd<float, 16> h = q.template select<16, 1>(0) + q.template select<16, 1>(16);
            simd<float, 8>  e = h.template select<8, 1>(0) + h.template select<8, 1>(8);
            simd<float, 4>  f = e.template select<4, 1>(0) + e.template select<4, 1>(4);
            block_store<float, 1>(pt + r, simd<float, 1>((float) f[0]), sp);
            block_store<float, 1>(pt + CT_R + r, simd<float, 1>((float) f[1]), sp);
            if (r == 0) {
                block_store<float, 2>(pt + 2 * CT_R, simd<float, 2>(f.template select<2, 1>(2)), sp);
            }
        }
    }
    auto get(syclexp::properties_tag) const { return syclexp::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// k2: ND dims per thread
template <int ND> struct ctl_out_kernel {
    static constexpr int per = CT_E / ND;  // threads per control
    ctl_par P;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace esimd;
        const int     id = (int) it.get_global_id(0);
        const int     c  = id / per;
        const int     d0 = (id - c * per) * ND;
        const float * wf = ct_pick(P.wf, c) + d0 * CT_R;
        const float * wg = ct_pick(P.wg, c) + d0 * CT_R;
        const float * pt = ct_pick(P.part, c);
        const float   eps = ct_pick(P.eps, c);
        simd<float, 64> V[2 * ND];
#pragma unroll
        for (int i = 0; i < ND; ++i) {
            V[i]      = block_load<float, 64>(wf + CT_R * i, lp);
            V[ND + i] = block_load<float, 64>(wg + CT_R * i, lp);
        }
        simd<float, 64> dc = block_load<float, 64>(pt, lp), dm = block_load<float, 64>(pt + CT_R, lp);
        simd<float, 2>  ss = block_load<float, 2>(pt + 2 * CT_R, lp);
        simd<float, ND> cu = block_load<float, ND>(ct_pick(P.cur, c) + d0, lp);
        simd<float, ND> ms = block_load<float, ND>(ct_pick(P.msg, c) + d0, lp);
        ss                 = esimd::inv(esimd::sqrt(ss * (1.0f / CT_E) + eps));
        simd<float, 64> g  = dc * (float) ss[0] + dm * (float) ss[1];
#pragma unroll
        for (int i = 0; i < 2 * ND; ++i) {
            V[i] = V[i] * g;
        }
        simd<float, 2 * ND> z = ct_sums<2 * ND>(V);
        z                     = esimd::max<float, 2 * ND>(esimd::min<float, 2 * ND>(z, simd<float, 2 * ND>(20.0f)), simd<float, 2 * ND>(-20.0f));
        simd<float, 2 * ND> t = 1.0f - 2.0f / (esimd::exp(simd<float, 2 * ND>(z + z)) + 1.0f);
        simd<float, ND> tf = t.template select<ND, 1>(0), tg = t.template select<ND, 1>(ND);
        block_store<float, ND>(ct_pick(P.out, c) + d0, (cu - tf * cu) + tg * ms, sp);
    }
    auto get(syclexp::properties_tag) const { return syclexp::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// k3: the norm, one work-group of CT_E / 64 threads per control
struct ctl_norm_kernel {
    static constexpr int NT = CT_E / 64;
    ctl_par P;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace esimd;
        slm_init<256>();
        const int       c = (int) it.get_group(0);
        const int       t = (int) it.get_local_id(0);
        simd<float, 64> x = block_load<float, 64>(ct_pick(P.out, c) + 64 * t, lp);
        simd<float, 64> w = block_load<float, 64>(ct_pick(P.nw, c) + 64 * t, lp);
        simd<float, 64> q = x * x;
        slm_scatter<float, 1>(simd<uint32_t, 1>((uint32_t) (4 * t)), simd<float, 1>(ch_sum64(q)));
        barrier();
        const float f = 1.0f / ch_sqrt(ch_rowsum(0, NT) / (float) CT_E + ct_pick(P.neps, c));
        block_store<float, 64>(ct_pick(P.dst, c) + 64 * t, x * f * w, sp);
    }
    auto get(syclexp::properties_tag) const { return syclexp::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// ---- MoE router: logits = W x (f32 [K, 128]), then sigmoid, + bias, top-n, weights p / (sum p + eps) * wsc ----------
// 32 work-groups of 8 threads, 4 rows each; the last work-group to finish (an atomic count) picks the experts.
constexpr int RT_K = 2304, RT_E = 128, RT_ROWS = 4, RT_WG = RT_E / RT_ROWS, RT_L = RT_K / 8;
struct rt_par {
    const float * W = nullptr, * x = nullptr, * bias = nullptr;
    float *       logits = nullptr;   // [128] scratch
    uint32_t *    counter = nullptr;  // 0 between kernels
    int32_t *     ids = nullptr;      // [nu]
    float *       wts = nullptr;      // [nu]
    float         eps = 0.0f, wsc = 1.0f;
    int32_t       nu = 8;
    int32_t       dbg = 0;  // GGML_SYCL_RT_DBG: 1 no top-k, 2 no count either
};
struct router_kernel {
    rt_par R;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace esimd;
        slm_init<256>();
        const int     wg = (int) it.get_group(0);
        const int     t  = (int) it.get_local_id(0);
        const float * xp = R.x + t * RT_L;
        const float * wp = R.W + (wg * RT_ROWS) * RT_K + t * RT_L;
        simd<float, 64> X[4], A[RT_ROWS];
        simd<float, 32> X4 = block_load<float, 32>(xp + 256, lp), W4[RT_ROWS];
        simd<float, 64> Wv[RT_ROWS][4];
#pragma unroll
        for (int r = 0; r < RT_ROWS; ++r) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                Wv[r][i] = block_load<float, 64>(wp + r * RT_K + 64 * i, lp);
            }
            W4[r] = block_load<float, 32>(wp + r * RT_K + 256, lp);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            X[i] = block_load<float, 64>(xp + 64 * i, lp);
        }
#pragma unroll
        for (int r = 0; r < RT_ROWS; ++r) {
            A[r] = (X[0] * Wv[r][0] + X[1] * Wv[r][1]) + (X[2] * Wv[r][2] + X[3] * Wv[r][3]);
            A[r].template select<32, 1>(0) += X4 * W4[r];
        }
        const simd<float, RT_ROWS> o = ct_sums<RT_ROWS>(A);
        slm_block_store<float, RT_ROWS>(16 * t, o);
        barrier();
        if (t != 0) {
            return;
        }
        // [t][4] for 8 threads, 4 floats 16 bytes apart: row r is element r of each
        simd<float, 32> q  = slm_block_load<float, 32>(0);
        simd<float, 4>  lg = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            lg += q.template select<4, 1>(4 * k);
        }
        block_store<float, 4>(R.logits + wg * RT_ROWS, lg, sp);
        if (R.dbg & 2) {
            return;
        }
        fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
        const simd<uint32_t, 1> old = atomic_update<atomic_op::inc, uint32_t, 1>(R.counter, simd<uint32_t, 1>(0u), simd_mask<1>(1));
        if (old[0] != (uint32_t) (RT_WG - 1)) {
            return;
        }
        // the last work-group: every row is there
        fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
        block_store<uint32_t, 1>(R.counter, simd<uint32_t, 1>(0u), sp);
        if (R.dbg & 1) {
            return;
        }
        simd<float, 128> l, b;
        l.template select<64, 1>(0)  = block_load<float, 64>(R.logits, lp);
        l.template select<64, 1>(64) = block_load<float, 64>(R.logits + 64, lp);
        b.template select<64, 1>(0)  = block_load<float, 64>(R.bias, lp);
        b.template select<64, 1>(64) = block_load<float, 64>(R.bias + 64, lp);
        simd<float, 128> p = 1.0f / (1.0f + esimd::exp(-l));
        simd<float, 128> sb = p + b;
        const simd<int, 128> ix(0, 1);
        simd<int32_t, 16> sel = 0;
        simd<float, 16>   pv  = 0.0f;
        float             sum = 0.0f;
        for (int r = 0; r < R.nu; ++r) {
            const float      m  = hmax<float>(sb);
            simd<int, 128>   ci = 1 << 30;
            ci.merge(ix, sb == m);
            const int        e  = hmin<int>(ci);
            const float      pe = p[e];
            sb[e]               = -INFINITY;
            sel[r]              = e;
            pv[r]               = pe;
            sum += pe;
        }
        simd<float, 16> w = pv * (R.wsc / (sum + R.eps));
        block_store<int32_t, 8>(R.ids, sel.template select<8, 1>(0), sp);
        block_store<float, 8>(R.wts, w.template select<8, 1>(0), sp);
    }
    auto get(syclexp::properties_tag) const { return syclexp::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

#undef CH_STAMP

}  // namespace ink_chain
