#pragma once

// [a770] Device side of the Inkling 2 decode chain kernels (ink-chain.cpp): one kernel launch for a whole gap between
// heavy kernels. Work-groups of 8 ESIMD threads, the role of a thread by work-group and local index. Threads hardly
// wait for each other (one barrier, for the 32 values of a q8_0 block): where several threads need the same small
// intermediate each computes it.
// Written for DG2 as measured (see ink-vm.cpp): what a thread executes is fetched cold (~0.5 ns per byte of code, so
// the work is spread over threads running the same short code rather than done by one), every memory round trip is
// ~0.4 us (weights are cold too, so the loads of a thread are issued together), no run-time-indexed registers, no long
// dependent ALU chains.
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

// y[r] = sum_k rt[k * 16 + r] * x[k] for 16 rows r and 64 NP values k: rt is the rotation transposed, one block of
// 16 rows. A pass loads 1024 floats at once (half of the 256 registers) and adds into 8 partial sums, so that no
// multiply-add waits for the previous one of its sum.
template <int NP> ESIMD_INLINE esimd::simd<float, 16> ch_rot(const float * rt, esimd::simd<float, 128> x) {
    using namespace esimd;
    simd<float, 128> acc = 0.0f;
    for (int p = 0; p < NP; ++p) {
        simd<float, 64> R[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            R[i] = block_load<float, 64>(rt + 64 * i, lp);
        }
        rt += 1024;
#pragma unroll
        for (int k = 0; k < 64; ++k) {
            simd<float, 16> rv = R[k / 4].template select<16, 1>(16 * (k % 4));
            simd<float, 16> av = acc.template select<16, 1>(16 * (k & 7));
            acc.template select<16, 1>(16 * (k & 7)) = av + rv * (float) x[k];
        }
        if (NP > 1) {
            simd<float, 64> xs = x.template select<64, 1>(64);
            x.template select<64, 1>(0) = xs;
        }
    }
    simd<float, 16> a0 = acc.template select<16, 1>(0), a1 = acc.template select<16, 1>(16), a2 = acc.template select<16, 1>(32),
                    a3 = acc.template select<16, 1>(48), a4 = acc.template select<16, 1>(64), a5 = acc.template select<16, 1>(80),
                    a6 = acc.template select<16, 1>(96), a7 = acc.template select<16, 1>(112);
    a0 = a0 + a1; a2 = a2 + a3; a4 = a4 + a5; a6 = a6 + a7;
    a0 = a0 + a2; a4 = a4 + a6;
    return a0 + a4;
}

// one head (128 channels) of the K or V path of a decode step:
//   x = (cur + conv(past, cur)) * conv_scale and the state store, then K: x * gain / max(|x|, eps), V: x / sqrt(mean(x^2) + eps),
//   the rotation (128x128 for K, 64x64 on each half for V) and the row of the KV cache (q8_0 or f16)
struct kv_par {
    const float *    cur    = nullptr;  // [C]
    const float *    past   = nullptr;  // [3 C], per channel
    const float *    taps   = nullptr;  // [4][C]: w[4c + j] at j C + c
    float *          state  = nullptr;  // [3 C]
    const float *    rot_t  = nullptr;  // the rotation in blocks of 16 rows, each [k][16]; null: none
    char *           kv     = nullptr;  // KV tensor data
    const uint32_t * idx    = nullptr;  // row index (i64, low dword)
    int32_t          kv_stride = 0;     // bytes per row
    int32_t          C         = 0;
    int32_t          f16       = 0;     // KV rows are f16 (else q8_0)
    float            conv_scale = 1.0f;
    float            gain       = 1.0f;  // K
    float            eps        = 0.0f;
    int32_t          nwg        = 0;     // heads (0: no such chain)
    int32_t          dbg        = 0;     // timing ablations
};

// one head of the Q path: x = q * w, x * gain / max(|x|, eps), rotation
struct q_par {
    const float * q     = nullptr;  // [128, H]
    const float * w     = nullptr;  // [128, H]
    const float * rot_t = nullptr;  // the rotation in blocks of 16 rows, each [k][16]; null: none
    float *       dst   = nullptr;  // [128, H]
    float         gain  = 1.0f, eps = 0.0f;
    int32_t       nwg   = 0;
};

// the relative-position table: R = (r * w) * gain / max(|.|, eps) per column of 16,
// dst[row + drows * c] = sum_k bias[k, row] R[k, c] - sinks[c] (bias rows past rows_a are 0)
struct r_par {
    const float * r     = nullptr;  // [16, 24]
    const float * w     = nullptr;  // [16, 24]
    const float * bias  = nullptr;  // [16, rows_a]
    const float * sinks = nullptr;  // [24]
    float *       dst   = nullptr;  // [drows, 24]
    float         gain  = 1.0f, eps = 0.0f;
    int32_t       rows_a = 0, drows = 0;
    int32_t       nwg    = 0;       // ceil(drows / 16)
};

// PROF: clock stamps of thread 0 of the first K, Q and table work-groups (and of the state thread) into prof
#define CH_STAMP(on, i)                                                                                    \
    do {                                                                                                   \
        if (PROF) {                                                                                        \
            if (on) {                                                                                      \
                scatter<uint64_t, 1>(prof + (i), simd<uint32_t, 1>(0u), simd<uint64_t, 1>(rdtsc()));       \
            }                                                                                              \
        }                                                                                                  \
    } while (0)

template <bool PROF> struct attn_prep_kernel_t {
    kv_par     K, V;
    q_par      Q;
    r_par      R;
    uint64_t * prof = nullptr;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace esimd;
        slm_init<512>();
        const int                t = (int) it.get_local_id(0);
        const int                g = (int) it.get_group(0);
        const simd<int, 16>      lane(0, 1);
        const simd<uint32_t, 16> off4(0, 4);
        const simd<uint32_t, 16> off12(0, 12);
        const bool               pk = PROF && g == 0 && t == 0 && K.nwg > 0, ps = PROF && g == 0 && t == 4 && K.nwg > 0;
        const bool               pq = PROF && g == K.nwg + V.nwg && t == 0 && Q.nwg > 0;
        const bool               pr = PROF && g == K.nwg + V.nwg + Q.nwg && t == 0;
        CH_STAMP(pk, 0);
        CH_STAMP(pq, 16);
        CH_STAMP(pr, 32);
        if (g < K.nwg + V.nwg) {
            // every thread: the head's vector and 16 rows of its rotation; then threads 0..3 a q8_0 block (32 values)
            // each, thread 4 the state
            const bool     isv  = g >= K.nwg;
            const kv_par & P    = isv ? V : K;
            const int      h    = isv ? g - K.nwg : g;
            const float *  past = P.past + 384 * h;
            const float *  cur  = P.cur + 128 * h;
            {
                const float *   tp = P.taps + 128 * h;
                simd<float, 64> W[4][2], Cx[2];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        W[j][i] = block_load<float, 64>(tp + j * P.C + 64 * i, lp);
                    }
                }
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    Cx[i] = block_load<float, 64>(cur + 64 * i, lp);
                }
                simd<float, 128> X = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const simd_mask<16> gm = (P.dbg & 1) == 0;
                    simd<float, 16> p0 = gather<float, 16>(past + 48 * j, off12, gm, simd<float, 16>(0.0f));
                    simd<float, 16> p1 = gather<float, 16>(past + 48 * j + 1, off12, gm, simd<float, 16>(0.0f));
                    simd<float, 16> p2 = gather<float, 16>(past + 48 * j + 2, off12, gm, simd<float, 16>(0.0f));
                    simd<float, 16> w0 = W[0][j / 4].template select<16, 1>(16 * (j % 4));
                    simd<float, 16> w1 = W[1][j / 4].template select<16, 1>(16 * (j % 4));
                    simd<float, 16> w2 = W[2][j / 4].template select<16, 1>(16 * (j % 4));
                    simd<float, 16> w3 = W[3][j / 4].template select<16, 1>(16 * (j % 4));
                    simd<float, 16> c  = Cx[j / 4].template select<16, 1>(16 * (j % 4));
                    X.template select<16, 1>(16 * j) = ((p0 * w0 + p1 * w1) + (p2 * w2 + c * (w3 + 1.0f))) * P.conv_scale;
                }
                CH_STAMP(pk, 1);
                const float ss = ch_sum128(X * X);
                const float qn = ch_sqrt(ss);
                const float sk = P.gain / (qn > P.eps ? qn : P.eps);
                const float sv = 1.0f / ch_sqrt(ss * (1.0f / 128.0f) + P.eps);
                const float sc = isv ? sv : sk;
                CH_STAMP(pk, 2);
                simd<float, 16> y = 0.0f;
                if (P.rot_t == nullptr) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        y.merge(simd<float, 16>(X.template select<16, 1>(16 * i)), simd_mask<16>(t == i));
                    }
                } else if (isv) {
                    simd<float, 64> xh = X.template select<64, 1>(0);
                    xh.merge(simd<float, 64>(X.template select<64, 1>(64)), simd_mask<64>(t >= 4));
                    X.template select<64, 1>(0) = xh;
                    y = ch_rot<1>(P.rot_t + (t & 3) * 1024, X);
                } else {
                    y = ch_rot<2>(P.rot_t + t * 2048, X);
                }
                CH_STAMP(pk, 3);
                slm_block_store<float, 16>(64 * t, y * sc);
                CH_STAMP(pk, 4);
            }
            if (P.dbg & 2) {
                return;
            }
            barrier();
            if (P.dbg & 4) {
                return;
            }
            CH_STAMP(pk, 5);
            CH_STAMP(ps, 48);
            if (t < 4 && !(P.dbg & 8)) {
                simd<float, 32> y   = slm_block_load<float, 32>(128 * t);
                const uint32_t  row = gather<uint32_t, 1>(P.idx, simd<uint32_t, 1>(0u))[0];
                char *          rp  = P.kv + row * (uint32_t) P.kv_stride;
                CH_STAMP(pk, 6);
                if (P.f16) {
                    simd<sycl::half, 32> hv = convert<sycl::half>(y);
                    simd<uint32_t, 16>   ow = hv.template bit_cast_view<uint32_t>();
                    block_store<uint32_t, 16>((uint32_t *) (rp + 256 * h + 64 * t), ow, sp);
                } else {
                    // f16 scale, 32 int8 (rounded half away from zero)
                    simd<float, 32> ay  = esimd::abs(y);
                    simd<float, 16> m16 = (esimd::max)(simd<float, 16>(ay.template select<16, 1>(0)), simd<float, 16>(ay.template select<16, 1>(16)));
                    simd<float, 8>  m8  = (esimd::max)(simd<float, 8>(m16.template select<8, 1>(0)), simd<float, 8>(m16.template select<8, 1>(8)));
                    simd<float, 4>  m4  = (esimd::max)(simd<float, 4>(m8.template select<4, 1>(0)), simd<float, 4>(m8.template select<4, 1>(4)));
                    const float     ma  = (float) m4[0] > (float) m4[1] ? (float) m4[0] : (float) m4[1];
                    const float     mb  = (float) m4[2] > (float) m4[3] ? (float) m4[2] : (float) m4[3];
                    const float     dd  = (ma > mb ? ma : mb) / 127.0f;
                    const float     id  = dd != 0.0f ? 1.0f / dd : 0.0f;
                    simd<float, 32> s   = y * id;
                    CH_STAMP(pk, 7);
                    simd<float, 32> hf  = 0.5f;
                    hf.merge(simd<float, 32>(-0.5f), s < 0.0f);
                    simd<int8_t, 32>    qb = convert<int8_t>(convert<int>(s + hf));
                    simd<sycl::half, 1> dh = convert<sycl::half>(simd<float, 1>(dd));
                    simd<uint8_t, 2>    db = dh.template bit_cast_view<uint8_t>();
                    uint8_t *           bp = (uint8_t *) (rp + 136 * h + 34 * t);
                    scatter<uint8_t, 2>(bp, simd<uint32_t, 2>(0u, 1u), db);
                    scatter<int8_t, 32>((int8_t *) (bp + 2), simd<uint32_t, 32>(0u, 1u), qb);
                    CH_STAMP(pk, 8);
                }
            } else if (t == 4 && !(P.dbg & 16)) {
                // the stored values one float up, then cur into every third place (stores of one thread keep their order)
                simd<float, 64> Pv[5], Cx[2];
#pragma unroll
                for (int i = 0; i < 5; ++i) {
                    Pv[i] = block_load<float, 64>(past + 64 * i + 1, lp);
                }
                simd<float, 32> Pa = block_load<float, 32>(past + 321, lp);  // 321 .. 352 of 384
                simd<float, 16> Pb = block_load<float, 16>(past + 353, lp);  // 353 .. 368
                simd<float, 16> Pm = block_load<float, 16>(past + 368, lp);  // 368 .. 383
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    Cx[i] = block_load<float, 64>(cur + 64 * i, lp);
                }
                float * st = P.state + 384 * h;
#pragma unroll
                for (int i = 0; i < 5; ++i) {
                    block_store<float, 64>(st + 64 * i, Pv[i], sp);
                }
                block_store<float, 32>(st + 320, Pa, sp);
                block_store<float, 16>(st + 352, Pb, sp);
                simd<float, 16> Pe = 0.0f;
                Pe.template select<15, 1>(0) = Pm.template select<15, 1>(1);
                block_store<float, 16>(st + 368, Pe, sp);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    scatter<float, 16>(st + 48 * j + 2, off12, simd<float, 16>(Cx[j / 4].template select<16, 1>(16 * (j % 4))));
                }
                CH_STAMP(ps, 49);
            }
        } else if (g < K.nwg + V.nwg + Q.nwg) {
            // every thread: the head's vector, then its 16 rows of the rotation (without one: thread 0 stores it all)
            const int h = g - K.nwg - V.nwg;
            if (Q.rot_t != nullptr || t == 0) {
                simd<float, 64> Xq[2], Wq[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    Xq[i] = block_load<float, 64>(Q.q + 128 * h + 64 * i, lp);
                    Wq[i] = block_load<float, 64>(Q.w + 128 * h + 64 * i, lp);
                }
                simd<float, 128> X = 0.0f;
                X.template select<64, 1>(0)  = Xq[0] * Wq[0];
                X.template select<64, 1>(64) = Xq[1] * Wq[1];
                const float qn = ch_sqrt(ch_sum128(X * X));
                const float sc = Q.gain / (qn > Q.eps ? qn : Q.eps);
                CH_STAMP(pq, 17);
                if (Q.rot_t != nullptr) {
                    simd<float, 16> y = ch_rot<2>(Q.rot_t + t * 2048, X);
                    CH_STAMP(pq, 18);
                    block_store<float, 16>(Q.dst + 128 * h + 16 * t, y * sc, sp);
                    CH_STAMP(pq, 19);
                } else {
                    X = X * sc;
                    block_store<float, 64>(Q.dst + 128 * h, simd<float, 64>(X.template select<64, 1>(0)), sp);
                    block_store<float, 64>(Q.dst + 128 * h + 64, simd<float, 64>(X.template select<64, 1>(64)), sp);
                }
            }
        } else {
            // a block of 16 rows per work-group, 3 columns per thread
            const int           r0   = 16 * (g - K.nwg - V.nwg - Q.nwg);
            const simd_mask<16> m    = lane < (R.drows - r0);
            const simd_mask<16> ma   = lane < (R.rows_a - r0);
            const bool          full = R.drows - r0 >= 16;
            const simd_mask<16> mt   = m & (simd<int, 16>(full ? 0 : 1) != 0);
            simd<uint32_t, 16>  ro   = simd<uint32_t, 16>((lane + r0) * 64);
            simd<float, 16>     At[16], Xc[3], Wc[3];
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                At[q] = gather<float, 16>(R.bias + q, ro, ma, simd<float, 16>(0.0f));
            }
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                Xc[c] = block_load<float, 16>(R.r + 48 * t + 16 * c, lp);
                Wc[c] = block_load<float, 16>(R.w + 48 * t + 16 * c, lp);
            }
            simd<float, 4> sk = gather<float, 4>(R.sinks + 3 * t, simd<uint32_t, 4>(0u, 4u), simd<int, 4>(0, 1) < 3, simd<float, 4>(0.0f));
            float *        op = R.dst + r0 + R.drows * 3 * t;
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                simd<float, 16> x  = Xc[c] * Wc[c];
                const float     qn = ch_sqrt(ch_sum16(x * x));
                const float     sc = R.gain / (qn > R.eps ? qn : R.eps);
                simd<float, 16> a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
                for (int q = 0; q < 16; q += 4) {
                    a0 = a0 + At[q] * (float) x[q];
                    a1 = a1 + At[q + 1] * (float) x[q + 1];
                    a2 = a2 + At[q + 2] * (float) x[q + 2];
                    a3 = a3 + At[q + 3] * (float) x[q + 3];
                }
                a0 = ((a0 + a1) + (a2 + a3)) * sc - (float) sk[c];
                block_store<float, 16>(op + R.drows * c, a0, simd_mask<1>(full), sp);
                scatter<float, 16>(op + R.drows * c, off4, a0, mt);
                CH_STAMP(pr, 33 + c);
            }
        }
    }
    auto get(syclexp::properties_tag) const { return syclexp::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

using attn_prep_kernel = attn_prep_kernel_t<false>;
#undef CH_STAMP

}  // namespace ink_chain
