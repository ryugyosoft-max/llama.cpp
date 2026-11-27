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
            simd<float, 16> x = ((p0 * w0 + p1 * w1) + (p2 * w2 + c * (w3 + 1.0f))) * P.conv_scale;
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
            const float sc = Q.gain / (qn > Q.eps ? qn : Q.eps) * (Q.rot ? 0.08838834764831845f : 1.0f);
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
            // sinks[3 t .. 3 t + 2]: 4 floats that end inside the 24
            simd<float, 4> s4 = block_load<float, 4>(R.sinks + 3 * t - (t == 7 ? 1 : 0), lp);
            simd<float, 4> sk = s4;
            sk.template select<3, 1>(0).merge(simd<float, 3>(s4.template select<3, 1>(1)), simd_mask<3>(t == 7));
            float *        op = R.dst + r0 + R.drows * 3 * t;
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                simd<float, 16> x  = Xc[c] * Wc[c];
                const float     qn = ch_sqrt(ch_sum16(x * x));
                const float     sc = R.gain / (qn > R.eps ? qn : R.eps);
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
#undef CH_STAMP

}  // namespace ink_chain
