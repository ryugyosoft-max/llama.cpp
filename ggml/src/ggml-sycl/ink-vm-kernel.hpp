#pragma once

// [a770] Device side of the decode megakernel (ink-vm.cpp): the instruction format and the ESIMD interpreter kernel.
// Kept free of ggml types so that a stand-alone probe can time it.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cmath>
#include <cstdint>

namespace ink_vm {
namespace esimd   = sycl::ext::intel::esimd;
namespace syclexp = sycl::ext::oneapi::experimental;

#ifndef VM_T
#define VM_T 32  // hardware threads of the work-group
#endif
constexpr int VM_FETCH   = 4;                        // instructions fetched at a time, one batch ahead (the list is padded)
constexpr int VM_NB      = 2;                        // 64-float blocks per step
constexpr int VM_W       = 64 * VM_NB;               // floats per step
constexpr int VM_SLM_RED = 0;                        // VM_T partial sums
constexpr int VM_SLM_DOT = 256;                      // VM_T x 32 partial dot products
constexpr int VM_SLM     = VM_SLM_DOT + VM_T * 128;

// VM_EW: one step (chunk <= VM_W, n a multiple of 64) of dst = a*fp0 + b*fp1 + fp2 (sub 0) or a*b (sub 1), no branches;
// VM_EWX: every other element-wise form; VM_BAR: work-group barrier
enum : int32_t {
    VM_EW, VM_COPY2D, VM_NORM1, VM_ROWS, VM_DOTS, VM_MM, VM_MM16, VM_CONV, VM_WSUM, VM_SETROWS, VM_GETROWS, VM_ARGSORT, VM_EWX, VM_BAR,
    VM_CONVW, VM_SITU,
};
enum : int32_t { EW_ADD, EW_SUB, EW_MUL, EW_DIV, EW_COPY, EW_TANH, EW_SIGMOID, EW_LOG, EW_CLAMP, EW_SCALE, EW_FILL };
enum : int32_t { FL_FWD_A = 2, FL_FWD_B = 4, FL_HAS_B = 8, FL_FAST = 256 /* set on every VM_EW */, FL_BAR = 512 /* on every VM_BAR */ };

struct vm_ins {  // 32 dwords, loaded as two LSC blocks
    int32_t  op;
    int32_t  sub;
    int32_t  flags;
    int32_t  n;       // units (elements, rows, ...)
    int32_t  chunk;   // units per thread
    int32_t  ip[11];  // dwords 5..15
    float    fp[4];   // dwords 16..19
    int32_t  ix[4];   // dwords 20..23
    uint64_t p[4];    // dwords 24..31: dst, src0, src1, src2
};
static_assert(sizeof(vm_ins) == 128, "vm_ins is 32 dwords");

// ---- device side --------------------------------------------------------------------------------------------

constexpr esimd::properties lp{ esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::cached>,
                                esimd::alignment<4> };
constexpr esimd::properties sp{ esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<4> };

template <int N>
ESIMD_INLINE esimd::simd<float, N> ew_apply(int sub, esimd::simd<float, N> x, esimd::simd<float, N> y, float f0, float f1) {
    using namespace esimd;
    simd<float, N> r;
    switch (sub) {
        case EW_ADD: r = x + y; break;
        case EW_SUB: r = x - y; break;
        case EW_MUL: r = x * y; break;
        case EW_DIV: r = x / y; break;
        case EW_TANH: {
            simd<float, N> e = esimd::exp(x * 2.0f);
            r                = 1.0f - 2.0f / (e + 1.0f);
            break;
        }
        case EW_SIGMOID: {
            simd<float, N> e = esimd::exp(-x);
            r                = 1.0f / (e + 1.0f);
            break;
        }
        case EW_LOG: r = esimd::log(x); break;
        case EW_CLAMP: r = (esimd::min)((esimd::max)(x, simd<float, N>(f0)), simd<float, N>(f1)); break;
        case EW_SCALE: r = x * f0 + f1; break;
        case EW_FILL: r = f0; break;
        default: r = x; break;
    }
    return r;
}

ESIMD_INLINE float vm_sqrt(float x) {
    return esimd::sqrt(esimd::simd<float, 1>(x))[0];
}

// the sums of 16 vectors of 16 (v[16i .. 16i + 16) -> out[i]), level by level so that no add waits for another, in place
ESIMD_INLINE esimd::simd<float, 16> vm_rowsum16(esimd::simd<float, 256> & v) {
    using namespace esimd;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        v.template select<8, 1>(16 * i) = v.template select<8, 1>(16 * i) + v.template select<8, 1>(16 * i + 8);
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        v.template select<4, 1>(16 * i) = v.template select<4, 1>(16 * i) + v.template select<4, 1>(16 * i + 4);
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        v.template select<2, 1>(16 * i) = v.template select<2, 1>(16 * i) + v.template select<2, 1>(16 * i + 2);
    }
    simd<float, 16> r = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        r[i] = (float) v[16 * i] + (float) v[16 * i + 1];
    }
    return r;
}

// mat-mul with dot products of K = 16 KJ: RG rows of A per thread, CG columns of B at a time (RG CG = 16);
// dst[r + drows*c]. nr: valid rows of this thread (<= RG)
template <int KJ, int RG, int CG>
ESIMD_INLINE void vm_mm(const char * ac, const char * bc, char * dc, int r0, int nr, int cols, int ars, int bcs, int drows) {
    using namespace esimd;
    constexpr int K = 16 * KJ;
    const simd<int, 16> lane(0, 1);
    simd<float, RG * K> A = 0.0f;
#pragma unroll
    for (int rr = 0; rr < RG; ++rr) {
        const float * p = (const float *) (ac + (r0 + rr) * ars);
#pragma unroll
        for (int i = 0; i < K / 64; ++i) {
            A.template select<64, 1>(K * rr + 64 * i) = block_load<float, 64>(p + 64 * i, simd_mask<1>(rr < nr), simd<float, 64>(0.0f), lp);
        }
    }
    const simd<int, 16> lr = lane & (RG - 1), lc = lane >> (RG == 4 ? 2 : 1);
    simd<float, CG * K> B   = 0.0f;  // declared outside the loop: a zero vector made inside one stays alive beside it
    simd<float, 256>    acc = 0.0f;
    for (int c0 = 0; c0 < cols; c0 += CG) {
#pragma unroll
        for (int cq = 0; cq < CG; ++cq) {
            const float * p = (const float *) (bc + (c0 + cq) * bcs);
#pragma unroll
            for (int i = 0; i < K / 64; ++i) {
                B.template select<64, 1>(K * cq + 64 * i) = block_load<float, 64>(p + 64 * i, lp);
            }
        }
#pragma unroll
        for (int j = 0; j < KJ; ++j) {
#pragma unroll
            for (int cq = 0; cq < CG; ++cq) {
#pragma unroll
                for (int rr = 0; rr < RG; ++rr) {
                    simd<float, 16> av = A.template select<16, 1>(K * rr + 16 * j);
                    simd<float, 16> bv = B.template select<16, 1>(K * cq + 16 * j);
                    if (j == 0) {
                        acc.template select<16, 1>(16 * (rr + RG * cq)) = av * bv;
                    } else {
                        simd<float, 16> cv = acc.template select<16, 1>(16 * (rr + RG * cq));
                        acc.template select<16, 1>(16 * (rr + RG * cq)) = cv + av * bv;
                    }
                }
            }
        }
        simd<float, 16>     res = vm_rowsum16(acc);
        simd<uint32_t, 16>  o   = simd<uint32_t, 16>((lr + lc * drows + (r0 + drows * c0)) * 4);
        const simd_mask<16> m   = lr < nr;
        scatter<float, 16>((float *) dc, o, res, m);
    }
}

template <bool PROF> struct vm_kernel_t {
    const vm_ins * ins;   // n_ins instructions, in a buffer readable for 2 * VM_FETCH more
    int            n_ins;
    uint64_t *     prof;  // PROF: clock at each instruction start (thread 0), n_ins + 1 entries

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace esimd;
        slm_init<VM_SLM>();
        // Which EU pair a thread lands on is the dispatcher's business: packed (4 consecutive local ids per pair) in a
        // busy pipeline, round-robin on an idle GPU. The threads of a pair share its pipeline, so the work index is a
        // permutation of the local id whose every prefix spreads over the 8 pairs either way.
        const int                 tl = (int) it.get_local_id(0);
#if VM_T == 32
        const int                 t = (tl >> 2) + 8 * (((tl & 3) - (tl >> 3)) & 3);
#else
        const int                 t = tl;
#endif
        const simd<int, 16>       lane(0, 1);
        const simd<uint32_t, 16>  off4(0, 4);
        const uint32_t *          ip  = (const uint32_t *) ins;
        simd<float, VM_W>         fw  = 0.0f;  // what this thread's last element-wise step stored
        // On DG2 a branch (goto / join) costs 15-30 ns, a dependent ALU step ~12 ns and a memory round trip 0.16 us
        // (0.4 us when not in L3, as the instructions are), while independent instructions issue every cycle and
        // loads issued together overlap. So: instructions are fetched VM_FETCH at a time and one batch ahead, and the
        // common path below is straight-line code with predicated loads and stores.
        simd<uint32_t, 32 * VM_FETCH> nb = 0u;  // the next VM_FETCH instructions, in flight
#pragma unroll
        for (int i = 0; i < VM_FETCH / 2; ++i) {
            nb.template select<64, 1>(64 * i) = block_load<uint32_t, 64>(ip + 64 * i, lp);
        }
        for (int k0 = 0; k0 < n_ins; k0 += VM_FETCH) {
          simd<uint32_t, 32 * VM_FETCH> blk = nb;
          ip += 32 * VM_FETCH;
#pragma unroll
          for (int i = 0; i < VM_FETCH / 2; ++i) {
              nb.template select<64, 1>(64 * i) = block_load<uint32_t, 64>(ip + 64 * i, lp);
          }
          const int cnt = n_ins - k0 < VM_FETCH ? n_ins - k0 : VM_FETCH;
          for (int ki = 0; ki < cnt; ++ki) {
            const int          k = k0 + ki;
            simd<uint32_t, 32> w = blk.template select<32, 1>(0);
            // the batch moves down one instruction: registers addressed at run time would wait for every send in flight
#pragma unroll
            for (int j = 0; j < 2 * (VM_FETCH - 1); ++j) {
                blk.template select<16, 1>(16 * j) = blk.template select<16, 1>(16 * j + 32);
            }
            auto      wf    = w.template bit_cast_view<float>();
            auto      wp    = w.template bit_cast_view<uint64_t>();
            const int op    = (int) w[0];
            const int sub   = (int) w[1];
            const int fl    = (int) w[2];
            const int n     = (int) w[3];
            const int chunk = (int) w[4];
            char *       dc = (char *) (uintptr_t) (uint64_t) wp[12];
            const char * ac = (const char *) (uintptr_t) (uint64_t) wp[13];
            const char * bc = (const char *) (uintptr_t) (uint64_t) wp[14];
            const char * cc = (const char *) (uintptr_t) (uint64_t) wp[15];
            if constexpr (PROF) {
                if (t == 0) {
                    scatter<uint64_t, 1>(prof + k, simd<uint32_t, 1>(0u), simd<uint64_t, 1>(rdtsc()));
                }
            }
            const int e0 = t * chunk;
            const int e1 = e0 + chunk < n ? e0 + chunk : n;
            if (fl & FL_FAST) {  // VM_EW; a flag keeps this test out of the switch below
                if (e0 < n) {
                    float *       d = (float *) dc + e0;
                    const float * a = (const float *) ac + e0;
                    const float * b = (const float *) bc + e0;
                    const float   k1 = wf[16], k2 = wf[17], k3 = wf[18];
                    const simd_mask<1>  p0a = (fl & FL_FWD_A) == 0;
                    const simd_mask<1>  p0b = (fl & (FL_FWD_B | FL_HAS_B)) == FL_HAS_B;
                    const simd_mask<1>  s1  = e0 + 64 < e1;
                    const simd_mask<16> fa  = simd<int, 16>(fl & FL_FWD_A) != 0;
                    const simd_mask<16> fb  = simd<int, 16>(fl & FL_FWD_B) != 0;
                    simd<float, VM_W>   X = 0.0f, Y = 0.0f, R = 0.0f;
#pragma unroll
                    for (int j = 0; j < VM_W / 16; ++j) {
                        simd<float, 16> f = fw.template select<16, 1>(16 * j);
                        simd<float, 16> x = 0.0f, y = 0.0f;
                        x.merge(f, fa);
                        y.merge(f, fb);
                        X.template select<16, 1>(16 * j) = x;
                        Y.template select<16, 1>(16 * j) = y;
                    }
                    X.template select<64, 1>(0)  = block_load<float, 64>(a, p0a, simd<float, 64>(X.template select<64, 1>(0)), lp);
                    X.template select<64, 1>(64) = block_load<float, 64>(a + 64, p0a & s1, simd<float, 64>(X.template select<64, 1>(64)), lp);
                    Y.template select<64, 1>(0)  = block_load<float, 64>(b, p0b, simd<float, 64>(Y.template select<64, 1>(0)), lp);
                    Y.template select<64, 1>(64) = block_load<float, 64>(b + 64, p0b & s1, simd<float, 64>(Y.template select<64, 1>(64)), lp);
                    const simd_mask<16> mm = simd<int, 16>(sub) != 0;
#pragma unroll
                    for (int j = 0; j < VM_W / 16; ++j) {
                        simd<float, 16> x = X.template select<16, 1>(16 * j);
                        simd<float, 16> y = Y.template select<16, 1>(16 * j);
                        simd<float, 16> r = x * k1 + y * k2 + k3;
                        r.merge(x * y, mm);
                        R.template select<16, 1>(16 * j) = r;
                    }
                    block_store<float, 64>(d, simd<float, 64>(R.template select<64, 1>(0)), sp);
                    block_store<float, 64>(d + 64, simd<float, 64>(R.template select<64, 1>(64)), s1, sp);
                    fw = R;
                }
                continue;
            }
            if (fl & FL_BAR) {  // VM_BAR
                fence<memory_kind::global, fence_flush_op::none, fence_scope::group>();
                barrier();
                continue;
            }
            switch (op) {
                case VM_EWX: {
                    // dst[e] = f(a[e], b[..]); a: 0 contiguous, 1 rows of ip1 (a multiple of 64) every ip2 bytes,
                    // 2 the row *src2 of rows ip2 bytes apart; b: 0 none, 1 like dst, 2 one value, 3 a value per row
                    float *       d     = (float *) dc;
                    const float * a     = (const float *) ac;
                    const float * b     = (const float *) bc;
                    const int     amode = (int) w[5], rl = (int) w[6], ars = (int) w[7];
                    const int     bmode = (int) w[8], brs = (int) w[10];
                    const float   f0 = wf[16], f1 = wf[17], inv_brl = wf[18], inv_rl = wf[19];
                    if (e0 >= e1) {
                        break;
                    }
                    if (amode == 2) {
                        const uint32_t row = gather<uint32_t, 1>((const uint32_t *) cc, simd<uint32_t, 1>(0u))[0];
                        a                  = (const float *) (ac + row * (uint32_t) ars);
                    }
                    float bs = 0.0f;
                    if (bmode == 2) {
                        bs = gather<float, 1>(b, simd<uint32_t, 1>(0u))[0];
                    }
                    const int e1f = e1 & ~63;
                    simd<float, VM_W> X = 0.0f, Y = 0.0f, R = 0.0f;
                    for (int e = e0; e < e1f; e += VM_W) {
                        const int         nq = (e1f - e) >> 6;
                        if (sub != EW_FILL) {
                            if (fl & FL_FWD_A) {
                                X = fw;
                            } else {
#pragma unroll
                                for (int i = 0; i < VM_NB; ++i) {
                                    if (i < nq) {
                                        const float * p = a + e + 64 * i;
                                        if (amode == 1) {
                                            const int ee = e + 64 * i;
                                            const int r  = (int) (((float) ee + 0.5f) * inv_rl);
                                            p            = (const float *) (ac + r * ars) + (ee - r * rl);
                                        }
                                        X.template select<64, 1>(64 * i) = block_load<float, 64>(p, lp);
                                    }
                                }
                            }
                        }
                        if (bmode == 1) {
                            if (fl & FL_FWD_B) {
                                Y = fw;
                            } else {
#pragma unroll
                                for (int i = 0; i < VM_NB; ++i) {
                                    if (i < nq) {
                                        Y.template select<64, 1>(64 * i) = block_load<float, 64>(b + e + 64 * i, lp);
                                    }
                                }
                            }
                        } else if (bmode == 2) {
                            Y = bs;
                        } else if (bmode == 3) {
#pragma unroll
                            for (int i = 0; i < VM_NB; ++i) {
                                if (i < nq) {
#pragma unroll
                                    for (int j = 0; j < 4; ++j) {
                                        simd<float, 16> ev = convert<float>(simd<int, 16>(lane + (e + 64 * i + 16 * j))) + 0.5f;
                                        simd<int, 16>   r  = convert<int>(ev * inv_brl);
                                        Y.template select<16, 1>(64 * i + 16 * j) =
                                            gather<float, 16>(b, simd<uint32_t, 16>(r * brs));
                                    }
                                }
                            }
                        }
#pragma unroll
                        for (int i = 0; i < VM_NB; ++i) {
                            if (i < nq) {
                                simd<float, 64> xv = X.template select<64, 1>(64 * i);
                                simd<float, 64> yv = Y.template select<64, 1>(64 * i);
                                simd<float, 64> r  = ew_apply<64>(sub, xv, yv, f0, f1);
                                R.template select<64, 1>(64 * i) = r;
                                block_store<float, 64>(d + e + 64 * i, r, sp);
                            }
                        }
                        fw = R;
                    }
                    // the last, partial block of the tensor (the thread that holds its end)
                    for (int e = e1f; e < e1; e += 16) {
                        const simd_mask<16> m = lane < (e1 - e);
                        simd<float, 16>     x = 0.0f, y = 0.0f;
                        if (sub != EW_FILL) {
                            x = gather<float, 16>(a + e, off4, m);
                        }
                        if (bmode == 1) {
                            y = gather<float, 16>(b + e, off4, m);
                        } else if (bmode == 2) {
                            y = bs;
                        } else if (bmode == 3) {
                            simd<float, 16> ev = convert<float>(simd<int, 16>(lane + e)) + 0.5f;
                            simd<int, 16>   r  = convert<int>(ev * inv_brl);
                            y                  = gather<float, 16>(b, simd<uint32_t, 16>(r * brs), m);
                        }
                        simd<float, 16> r = ew_apply<16>(sub, x, y, f0, f1);
                        scatter<float, 16>(d + e, off4, r, m);
                    }
                    break;
                }
                case VM_COPY2D: {
                    // dst[i0*db0 + i1*db1] = src[i0*sb0 + i1*sb1] (bytes), e = i0 + m0*i1
                    const int   m0 = (int) w[5], sb0 = (int) w[6], sb1 = (int) w[7], db0 = (int) w[8], db1 = (int) w[9];
                    const int   cf = (int) w[10];
                    const float inv_m0 = wf[16];
                    simd<float, VM_W>    V = 0.0f;
                    simd<uint32_t, VM_W> D = 0u;
                    for (int e = e0; e < e1; e += VM_W) {
#pragma unroll
                        for (int j = 0; j < VM_W / 16; ++j) {
                            if (e + 16 * j < e1) {
                                const simd_mask<16> m  = lane < (e1 - e - 16 * j);
                                simd<int, 16>       ev = lane + (e + 16 * j);
                                simd<int, 16>       i1 = ev, i0 = 0;
                                if (m0 > 1) {
                                    i1 = convert<int>((convert<float>(ev) + 0.5f) * inv_m0);
                                    i0 = ev - i1 * m0;
                                }
                                simd<uint32_t, 16> so = i0 * sb0 + i1 * sb1;
                                D.template select<16, 1>(16 * j) = simd<uint32_t, 16>(i0 * db0 + i1 * db1);
                                if (cf & 1) {
                                    simd<int32_t, 16> iv = gather<int32_t, 16>((const int32_t *) ac, so, m);
                                    V.template select<16, 1>(16 * j) = convert<float>(iv);
                                } else {
                                    V.template select<16, 1>(16 * j) = gather<float, 16>((const float *) ac, so, m);
                                }
                            }
                        }
#pragma unroll
                        for (int j = 0; j < VM_W / 16; ++j) {
                            if (e + 16 * j < e1) {
                                const simd_mask<16> m = lane < (e1 - e - 16 * j);
                                scatter<float, 16>((float *) dc, simd<uint32_t, 16>(D.template select<16, 1>(16 * j)),
                                                   simd<float, 16>(V.template select<16, 1>(16 * j)), m);
                            }
                        }
                    }
                    break;
                }
                case VM_NORM1: {
                    // one row of n values (a multiple of 64, chunk <= VM_W): sub 0 rms_norm, 1 l2_norm; fp0 eps
                    float *             d   = (float *) dc + e0;
                    const float *       a   = (const float *) ac + e0;
                    const float         f0  = wf[16];
                    const simd_mask<1>  s0  = e0 < e1;
                    const simd_mask<1>  s1  = e0 + 64 < e1;
                    const simd_mask<1>  ld  = (fl & FL_FWD_A) == 0;
                    const simd_mask<16> fa  = simd<int, 16>(fl & FL_FWD_A) != 0;
                    const simd_mask<16> v0  = simd<int, 16>(e0 < e1 ? 1 : 0) != 0;
                    const simd_mask<16> v1  = simd<int, 16>(e0 + 64 < e1 ? 1 : 0) != 0;
                    simd<float, VM_W>   X   = 0.0f;
#pragma unroll
                    for (int j = 0; j < VM_W / 16; ++j) {
                        simd<float, 16> x = 0.0f;
                        x.merge(simd<float, 16>(fw.template select<16, 1>(16 * j)), fa & (j < 4 ? v0 : v1));
                        X.template select<16, 1>(16 * j) = x;
                    }
                    X.template select<64, 1>(0)  = block_load<float, 64>(a, ld & s0, simd<float, 64>(X.template select<64, 1>(0)), lp);
                    X.template select<64, 1>(64) = block_load<float, 64>(a + 64, ld & s1, simd<float, 64>(X.template select<64, 1>(64)), lp);
                    // 8 partial sums, then a tree
                    simd<float, 16> q0 = X.template select<16, 1>(0), q1 = X.template select<16, 1>(16), q2 = X.template select<16, 1>(32),
                                    q3 = X.template select<16, 1>(48), q4 = X.template select<16, 1>(64), q5 = X.template select<16, 1>(80),
                                    q6 = X.template select<16, 1>(96), q7 = X.template select<16, 1>(112);
                    q0 = q0 * q0; q1 = q1 * q1; q2 = q2 * q2; q3 = q3 * q3; q4 = q4 * q4; q5 = q5 * q5; q6 = q6 * q6; q7 = q7 * q7;
                    q0 = q0 + q1; q2 = q2 + q3; q4 = q4 + q5; q6 = q6 + q7;
                    q0 = q0 + q2; q4 = q4 + q6;
                    q0 = q0 + q4;
                    slm_scalar_store<float>(VM_SLM_RED + 4 * t, reduce<float>(q0, std::plus<>()));
                    barrier();
                    simd<float, VM_T> ps = slm_block_load<float, VM_T>(VM_SLM_RED);
                    const float       ss = reduce<float>(ps, std::plus<>());
                    float             sc;
                    if (sub == 0) {
                        sc = 1.0f / vm_sqrt(ss / (float) n + f0);
                    } else {
                        const float q = vm_sqrt(ss);
                        sc            = 1.0f / (q > f0 ? q : f0);
                    }
                    X = X * sc;
                    block_store<float, 64>(d, simd<float, 64>(X.template select<64, 1>(0)), s0, sp);
                    block_store<float, 64>(d + 64, simd<float, 64>(X.template select<64, 1>(64)), s1, sp);
                    fw = X;
                    break;
                }
                case VM_ROWS: {
                    // a thread per row of ip0 values (<= 64, or 128 / 192 / 256): sub 0 rms_norm, 1 l2_norm, 2 sum,
                    // 3 soft_max (rows <= 64 only); fp0 eps / scale
                    const int   ne0 = (int) w[5], ars = (int) w[6], drs = (int) w[7];
                    const float f0  = wf[16];
                    simd<float, 256> x = 0.0f;
                    for (int r = e0; r < e1; ++r) {
                        const float * ap = (const float *) (ac + r * ars);
                        float *       dp = (float *) (dc + r * drs);
                        if (ne0 > 64) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                if (64 * i < ne0) {
                                    x.template select<64, 1>(64 * i) = block_load<float, 64>(ap + 64 * i, lp);
                                }
                            }
                            simd<float, 16> acc = 0.0f;
#pragma unroll
                            for (int j = 0; j < 16; ++j) {
                                if (16 * j < ne0) {
                                    simd<float, 16> v = x.template select<16, 1>(16 * j);
                                    if (sub == 2) {
                                        acc += v;
                                    } else {
                                        acc += v * v;
                                    }
                                }
                            }
                            const float s = reduce<float>(acc, std::plus<>());
                            if (sub == 2) {
                                scatter<float, 1>(dp, simd<uint32_t, 1>(0u), simd<float, 1>(s));
                            } else {
                                float sc;
                                if (sub == 0) {
                                    sc = 1.0f / vm_sqrt(s / (float) ne0 + f0);
                                } else {
                                    const float q = vm_sqrt(s);
                                    sc            = 1.0f / (q > f0 ? q : f0);
                                }
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    if (64 * i < ne0) {
                                        simd<float, 64> rv = x.template select<64, 1>(64 * i) * sc;
                                        block_store<float, 64>(dp + 64 * i, rv, sp);
                                    }
                                }
                            }
                        } else {
                            const float     neutral = sub == 3 ? -INFINITY : 0.0f;
                            simd<float, 64> x       = neutral;
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                if (16 * j < ne0) {
                                    const simd_mask<16> m = lane < (ne0 - 16 * j);
                                    simd<float, 16>     v = gather<float, 16>(ap + 16 * j, off4, m);
                                    simd<float, 16>     z = neutral;
                                    z.merge(v, m);
                                    x.template select<16, 1>(16 * j) = z;
                                }
                            }
                            if (sub == 2) {
                                const float s = reduce<float>(x, std::plus<>());
                                scatter<float, 1>(dp, simd<uint32_t, 1>(0u), simd<float, 1>(s));
                            } else {
                                if (sub == 3) {
                                    simd<float, 64> y  = x * f0;
                                    const float     mx = hmax<float>(y);
                                    simd<float, 64> e  = esimd::exp(y - mx);
                                    const float     s  = reduce<float>(e, std::plus<>());
                                    x                  = e * (1.0f / s);
                                } else {
                                    simd<float, 64> q  = x * x;
                                    const float     s  = reduce<float>(q, std::plus<>());
                                    float           sc;
                                    if (sub == 0) {
                                        sc = 1.0f / vm_sqrt(s / (float) ne0 + f0);
                                    } else {
                                        const float g = vm_sqrt(s);
                                        sc            = 1.0f / (g > f0 ? g : f0);
                                    }
                                    x = x * sc;
                                }
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    if (16 * j < ne0) {
                                        const simd_mask<16> m = lane < (ne0 - 16 * j);
                                        scatter<float, 16>(dp + 16 * j, off4, simd<float, 16>(x.template select<16, 1>(16 * j)), m);
                                    }
                                }
                            }
                        }
                    }
                    break;
                }
                case VM_DOTS: {
                    // dst[r + rows*c] = sum_k A[k, r] B[k, c], K = n (a multiple of 64) split over the threads like an
                    // element-wise op (chunk <= VM_W). sub 0: f32 A, rows <= 8, cols <= 4; sub 1: bf16 A, one column,
                    // rows <= 32. Partials go through SLM (128 bytes per thread), then one thread per output sums them.
                    const int rows = (int) w[5], cols = (int) w[6], ars = (int) w[7], bcs = (int) w[8], nact = (int) w[10];
                    const float inv_rows = wf[16];
                    const simd_mask<1>  s0 = e0 < e1;
                    const simd_mask<1>  s1 = e0 + 64 < e1;
                    const uint32_t      so = VM_SLM_DOT + t * 128;
                    if (sub == 0) {
                        simd<float, 4 * VM_W> B = 0.0f, A = 0.0f;
                        simd<float, 256>      acc = 0.0f;
                        const simd_mask<16>   fb = simd<int, 16>((fl & FL_FWD_B) && e0 < e1 ? 1 : 0) != 0;
#pragma unroll
                        for (int j = 0; j < VM_W / 16; ++j) {
                            simd<float, 16> x = 0.0f;
                            x.merge(simd<float, 16>(fw.template select<16, 1>(16 * j)), fb);
                            B.template select<16, 1>(16 * j) = x;
                        }
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const float *      bp = (const float *) (bc + c * bcs) + e0;
                            const simd_mask<1> pc = c < cols && !(c == 0 && (fl & FL_FWD_B));
                            B.template select<64, 1>(c * VM_W)      = block_load<float, 64>(bp, pc & s0, simd<float, 64>(B.template select<64, 1>(c * VM_W)), lp);
                            B.template select<64, 1>(c * VM_W + 64) = block_load<float, 64>(bp + 64, pc & s1, simd<float, 64>(B.template select<64, 1>(c * VM_W + 64)), lp);
                        }
                        for (int r0 = 0; r0 < rows; r0 += 4) {
#pragma unroll
                            for (int rr = 0; rr < 4; ++rr) {
                                const float *      ap = (const float *) (ac + (r0 + rr) * ars) + e0;
                                const simd_mask<1> pr = r0 + rr < rows;
                                A.template select<64, 1>(rr * VM_W)      = block_load<float, 64>(ap, pr & s0, simd<float, 64>(0.0f), lp);
                                A.template select<64, 1>(rr * VM_W + 64) = block_load<float, 64>(ap + 64, pr & s1, simd<float, 64>(0.0f), lp);
                            }
#pragma unroll
                            for (int j = 0; j < VM_W / 16; ++j) {  // acc: [c][rr] x 16
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
#pragma unroll
                                    for (int rr = 0; rr < 4; ++rr) {
                                        simd<float, 16> av = A.template select<16, 1>(rr * VM_W + 16 * j);
                                        simd<float, 16> bv = B.template select<16, 1>(c * VM_W + 16 * j);
                                        if (j == 0) {
                                            acc.template select<16, 1>(16 * (rr + 4 * c)) = av * bv;
                                        } else {
                                            simd<float, 16> cv = acc.template select<16, 1>(16 * (rr + 4 * c));
                                            acc.template select<16, 1>(16 * (rr + 4 * c)) = cv + av * bv;
                                        }
                                    }
                                }
                            }
                            slm_block_store<float, 16>(so + 16 * r0, vm_rowsum16(acc));
                        }
                    } else {
                        simd<float, VM_W>      B   = 0.0f;
                        simd<uint32_t, 8 * 64> raw = 0u;  // 8 rows x 128 bf16
                        simd<float, 128>       acc = 0.0f;  // [rr] x 16
                        const simd_mask<16>    fb = simd<int, 16>((fl & FL_FWD_B) && e0 < e1 ? 1 : 0) != 0;
#pragma unroll
                        for (int j = 0; j < VM_W / 16; ++j) {
                            simd<float, 16> x = 0.0f;
                            x.merge(simd<float, 16>(fw.template select<16, 1>(16 * j)), fb);
                            B.template select<16, 1>(16 * j) = x;
                        }
                        {
                            const float *      bp = (const float *) bc + e0;
                            const simd_mask<1> pc = (fl & FL_FWD_B) == 0;
                            B.template select<64, 1>(0)  = block_load<float, 64>(bp, pc & s0, simd<float, 64>(B.template select<64, 1>(0)), lp);
                            B.template select<64, 1>(64) = block_load<float, 64>(bp + 64, pc & s1, simd<float, 64>(B.template select<64, 1>(64)), lp);
                        }
                        for (int r0 = 0; r0 < rows; r0 += 8) {
#pragma unroll
                            for (int rr = 0; rr < 8; ++rr) {
                                const uint32_t *   ap = (const uint32_t *) (ac + (r0 + rr) * ars + 2 * e0);
                                const simd_mask<1> pr = r0 + rr < rows;
                                raw.template select<32, 1>(rr * 64)      = block_load<uint32_t, 32>(ap, pr & s0, simd<uint32_t, 32>(0u), lp);
                                raw.template select<32, 1>(rr * 64 + 32) = block_load<uint32_t, 32>(ap + 32, pr & s1, simd<uint32_t, 32>(0u), lp);
                            }
                            auto rh = raw.template bit_cast_view<uint16_t>();
#pragma unroll
                            for (int j = 0; j < VM_W / 16; ++j) {
                                simd<float, 16> bv = B.template select<16, 1>(16 * j);
#pragma unroll
                                for (int rr = 0; rr < 8; ++rr) {
                                    simd<uint16_t, 16> h = rh.template select<16, 1>(rr * 128 + 16 * j);
                                    simd<uint32_t, 16> u = convert<uint32_t>(h);
                                    u                    = u << 16;
                                    simd<float, 16>    av = u.template bit_cast_view<float>();
                                    if (j == 0) {
                                        acc.template select<16, 1>(16 * rr) = av * bv;
                                    } else {
                                        simd<float, 16> cv = acc.template select<16, 1>(16 * rr);
                                        acc.template select<16, 1>(16 * rr) = cv + av * bv;
                                    }
                                }
                            }
                            // 8 row sums: 16 -> 8 -> 4 -> 2 -> 1, the rows side by side, in place
#pragma unroll
                            for (int rr = 0; rr < 8; ++rr) {
                                acc.template select<8, 1>(16 * rr) = acc.template select<8, 1>(16 * rr) + acc.template select<8, 1>(16 * rr + 8);
                            }
#pragma unroll
                            for (int rr = 0; rr < 8; ++rr) {
                                acc.template select<4, 1>(16 * rr) = acc.template select<4, 1>(16 * rr) + acc.template select<4, 1>(16 * rr + 4);
                            }
#pragma unroll
                            for (int rr = 0; rr < 8; ++rr) {
                                acc.template select<2, 1>(16 * rr) = acc.template select<2, 1>(16 * rr) + acc.template select<2, 1>(16 * rr + 2);
                            }
                            simd<float, 8> h1 = 0.0f;
#pragma unroll
                            for (int rr = 0; rr < 8; ++rr) {
                                h1[rr] = (float) acc[16 * rr] + (float) acc[16 * rr + 1];
                            }
                            slm_block_store<float, 8>(so + 4 * r0, h1);
                        }
                    }
                    barrier();
                    if (t < rows * cols) {
                        // f32: output (r, c) of a thread at 16*(r & ~3) + 4*((r & 3) + 4c); bf16: at 4r
                        uint32_t o = 4 * t;
                        if (sub == 0) {
                            const int c = (int) (((float) t + 0.5f) * inv_rows);
                            const int r = t - c * rows;
                            o           = 16 * (r & ~3) + 4 * ((r & 3) + 4 * c);
                        }
                        simd<float, VM_T> col = slm_gather<float, VM_T>(simd<uint32_t, VM_T>(VM_SLM_DOT + o, 128));
                        col.merge(simd<float, VM_T>(0.0f), simd<int, VM_T>(0, 1) >= nact);
                        const float sum = reduce<float>(col, std::plus<>());
                        scatter<float, 1>((float *) dc + t, simd<uint32_t, 1>(0u), simd<float, 1>(sum));
                    }
                    break;
                }
                case VM_MM: {
                    // dst[r + drows*c] = sum_k A[k, r] B[k, c]: sub 0: K = 128, 4 rows of A per thread, 4 columns at a time;
                    // sub 1: K = 64, 2 rows per thread, 8 columns at a time (cols a multiple of that, rows <= that x VM_T)
                    const int cols = (int) w[6], ars = (int) w[7], bcs = (int) w[8], drows = (int) w[9];
                    if (e0 < n) {
                        if (sub == 0) {
                            vm_mm<8, 4, 4>(ac, bc, dc, e0, e1 - e0, cols, ars, bcs, drows);
                        } else {
                            vm_mm<4, 2, 8>(ac, bc, dc, e0, e1 - e0, cols, ars, bcs, drows);
                        }
                    }
                    break;
                }
                case VM_MM16: {
                    // K = 16: dst[r + drows*c] = sum_k A[k, r] B[k, c] - bias[c]; A has ip0 rows (rows from there up to
                    // n = drows are zero: a padded table), B contiguous [16, cols <= 24], bias (src2, stride ip5) optional.
                    // 16 rows at a time as vectors (A gathered by column); units = rows, chunk a multiple of 16
                    const int rows_a = (int) w[5], cols = (int) w[6], ars = (int) w[7], drows = (int) w[9], bst = (int) w[10];
                    if (e0 < e1) {
                        simd<float, 384> B = 0.0f, acc = 0.0f;
                        simd<float, 256> At = 0.0f;
#pragma unroll
                        for (int i = 0; i < 6; ++i) {
                            B.template select<64, 1>(64 * i) =
                                block_load<float, 64>((const float *) bc + 64 * i, simd_mask<1>(4 * i < cols), simd<float, 64>(0.0f), lp);
                        }
                        simd<float, 32> bias = 0.0f;
                        if (bst) {
                            bias = gather<float, 32>((const float *) cc, simd<uint32_t, 32>(0u, (uint32_t) bst), simd<int, 32>(0, 1) < cols,
                                                     simd<float, 32>(0.0f));
                        }
                        for (int r0 = e0; r0 < e1; r0 += 16) {
                            const simd_mask<16> m  = lane < (e1 - r0);
                            const simd_mask<16> ma = lane < (rows_a - r0);
                            simd<uint32_t, 16>  ro = simd<uint32_t, 16>((lane + r0) * ars);
#pragma unroll
                            for (int q = 0; q < 16; ++q) {
                                At.template select<16, 1>(16 * q) = gather<float, 16>((const float *) ac + q, ro, ma, simd<float, 16>(0.0f));
                            }
#pragma unroll
                            for (int c = 0; c < 24; ++c) {
                                acc.template select<16, 1>(16 * c) = simd<float, 16>(-(float) bias[c]);
                            }
#pragma unroll
                            for (int q = 0; q < 16; ++q) {
                                simd<float, 16> av = At.template select<16, 1>(16 * q);
#pragma unroll
                                for (int c = 0; c < 24; ++c) {
                                    const float     bv = B[16 * c + q];
                                    simd<float, 16> cv = acc.template select<16, 1>(16 * c);
                                    acc.template select<16, 1>(16 * c) = cv + av * bv;
                                }
                            }
                            const bool full = e1 - r0 >= 16;
#pragma unroll
                            for (int c = 0; c < 24; ++c) {
                                simd<float, 16> ov = acc.template select<16, 1>(16 * c);
                                float *         op = (float *) dc + r0 + drows * c;
                                block_store<float, 16>(op, ov, simd_mask<1>(full && c < cols), sp);
                                scatter<float, 16>(op, off4, ov, m & (simd<int, 16>(!full && c < cols ? 1 : 0) != 0));
                            }
                        }
                    }
                    break;
                }
                case VM_CONV: {
                    // dst[c] = sum_q x[4c + q] w[4c + q] (one token, 4 taps), n channels (a multiple of 64)
                    float *       d = (float *) dc;
                    const float * x = (const float *) ac;
                    const float * wt = (const float *) bc;
                    simd<float, 4 * VM_W> X4 = 0.0f, W4 = 0.0f;
                    simd<float, VM_W>     R  = 0.0f;
                    for (int e = e0; e < e1; e += VM_W) {
                        const int nq = (e1 - e) >> 6;
#pragma unroll
                        for (int i = 0; i < VM_NB; ++i) {
                            if (i < nq) {
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    X4.template select<64, 1>(256 * i + 64 * q) = block_load<float, 64>(x + 4 * (e + 64 * i) + 64 * q, lp);
                                    W4.template select<64, 1>(256 * i + 64 * q) = block_load<float, 64>(wt + 4 * (e + 64 * i) + 64 * q, lp);
                                }
                            }
                        }
#pragma unroll
                        for (int i = 0; i < VM_NB; ++i) {
                            if (i < nq) {
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    simd<float, 64> xv = X4.template select<64, 1>(256 * i + 64 * j);
                                    simd<float, 64> wv = W4.template select<64, 1>(256 * i + 64 * j);
                                    simd<float, 64> pr = xv * wv;
                                    simd<float, 16> o  = pr.template select<16, 4>(0) + pr.template select<16, 4>(1) +
                                                         pr.template select<16, 4>(2) + pr.template select<16, 4>(3);
                                    R.template select<16, 1>(64 * i + 16 * j) = o;
                                }
                                block_store<float, 64>(d + e + 64 * i, simd<float, 64>(R.template select<64, 1>(64 * i)), sp);
                            }
                        }
                        fw = R;
                    }
                    break;
                }
                case VM_WSUM: {
                    // dst[e] = sum_{k < ip0} w[k] w2[k] a[e + k*ip1 bytes] (<= 8 terms; w2 optional), one step
                    const int nk = (int) w[5], ast = (int) w[6], wst = (int) w[7], w2st = (int) w[8];
                    if (e0 < e1) {
                        float *             d  = (float *) dc + e0;
                        const simd_mask<1>  s1 = e0 + 64 < e1;
                        const simd_mask<8>  mk = simd<int, 8>(0, 1) < nk;
                        simd<float, 8>      wv = gather<float, 8>((const float *) bc, simd<uint32_t, 8>(0u, (uint32_t) wst), mk, simd<float, 8>(0.0f));
                        simd<float, 8>      w2 = 1.0f;
                        if (w2st) {
                            w2 = gather<float, 8>((const float *) cc, simd<uint32_t, 8>(0u, (uint32_t) w2st), mk, simd<float, 8>(0.0f));
                        }
                        wv = wv * w2;
                        simd<float, 8 * VM_W> X = 0.0f;
#pragma unroll
                        for (int q = 0; q < 8; ++q) {
                            const float *      p  = (const float *) (ac + q * ast) + e0;
                            const simd_mask<1> pk = q < nk;
                            X.template select<64, 1>(q * VM_W)      = block_load<float, 64>(p, pk, simd<float, 64>(0.0f), lp);
                            X.template select<64, 1>(q * VM_W + 64) = block_load<float, 64>(p + 64, pk & s1, simd<float, 64>(0.0f), lp);
                        }
                        simd<float, VM_W> R = 0.0f;
#pragma unroll
                        for (int q = 0; q < 8; ++q) {
                            const float wk = wv[q];
#pragma unroll
                            for (int j = 0; j < VM_W / 16; ++j) {
                                simd<float, 16> xv = X.template select<16, 1>(q * VM_W + 16 * j);
                                simd<float, 16> rv = R.template select<16, 1>(16 * j);
                                R.template select<16, 1>(16 * j) = rv + xv * wk;
                            }
                        }
                        block_store<float, 64>(d, simd<float, 64>(R.template select<64, 1>(0)), sp);
                        block_store<float, 64>(d + 64, simd<float, 64>(R.template select<64, 1>(64)), s1, sp);
                        fw = R;
                    }
                    break;
                }
                case VM_SETROWS: {
                    // f32 values (n, a multiple of 64) -> row *src2 of a q8_0 (sub 0) or f16 (sub 1) tensor, rows ip0 bytes
                    const float * a = (const float *) ac;
                    if (e0 >= e1) {
                        break;
                    }
                    const uint32_t row = gather<uint32_t, 1>((const uint32_t *) bc, simd<uint32_t, 1>(0u))[0];
                    char *         rp  = dc + row * (uint32_t) w[5];
                    simd<float, VM_W> X = 0.0f;
                    for (int e = e0; e < e1; e += VM_W) {
                        const int nq = (e1 - e) >> 6;
                        if (fl & FL_FWD_A) {
                            X = fw;
                        } else {
#pragma unroll
                            for (int i = 0; i < VM_NB; ++i) {
                                if (i < nq) {
                                    X.template select<64, 1>(64 * i) = block_load<float, 64>(a + e + 64 * i, lp);
                                }
                            }
                        }
#pragma unroll
                        for (int i = 0; i < VM_NB; ++i) {
                            if (i < nq) {
                                simd<float, 64> v = X.template select<64, 1>(64 * i);
                                if (sub == 0) {
                                    simd<uint8_t, 68> ob = 0;
                                    auto              oh = ob.template bit_cast_view<uint16_t>();
                                    auto              oq = ob.template bit_cast_view<int8_t>();
#pragma unroll
                                    for (int h = 0; h < 2; ++h) {
                                        simd<float, 32> vv   = v.template select<32, 1>(32 * h);
                                        const float     amax = hmax<float>(simd<float, 32>(esimd::abs(vv)));
                                        const float     dd   = amax / 127.0f;
                                        const float     id   = dd != 0.0f ? 1.0f / dd : 0.0f;
                                        simd<float, 32> s    = vv * id;
                                        simd<float, 32> hf   = 0.5f;
                                        hf.merge(simd<float, 32>(-0.5f), s < 0.0f);
                                        simd<int, 32>   qi = convert<int>(s + hf);
                                        simd<sycl::half, 1> dh = simd<float, 1>(dd);
                                        oh[17 * h]                            = dh.template bit_cast_view<uint16_t>()[0];
                                        oq.template select<32, 1>(34 * h + 2) = convert<int8_t>(qi);
                                    }
                                    simd<uint32_t, 17> ow = ob.template bit_cast_view<uint32_t>();
                                    uint32_t *         p  = (uint32_t *) (rp + ((e + 64 * i) >> 5) * 34);
                                    block_store<uint32_t, 16>(p, simd<uint32_t, 16>(ow.template select<16, 1>(0)), sp);
                                    scatter<uint32_t, 1>(p + 16, simd<uint32_t, 1>(0u), simd<uint32_t, 1>(ow[16]));
                                } else {
                                    simd<sycl::half, 64> hv = v;
                                    simd<uint32_t, 32>   ow = hv.template bit_cast_view<uint32_t>();
                                    block_store<uint32_t, 32>((uint32_t *) (rp + 2 * (e + 64 * i)), ow, sp);
                                }
                            }
                        }
                    }
                    break;
                }
                case VM_GETROWS: {
                    // dst[e] = src[idx[e] * ip0 bytes] (rows of one value)
                    const int rs = (int) w[5];
                    for (int e = e0; e < e1; e += 16) {
                        const simd_mask<16> m  = lane < (e1 - e);
                        simd<int32_t, 16>   ix = gather<int32_t, 16>((const int32_t *) bc + e, off4, m);
                        simd<float, 16>     v  = gather<float, 16>((const float *) ac, simd<uint32_t, 16>(ix * rs), m);
                        scatter<float, 16>((float *) dc + e, off4, v, m);
                    }
                    break;
                }
                case VM_ARGSORT: {
                    // one row of 128 values, a thread per 16: dst[rank(j)] = j; sub 1 = descending.
                    // rank = number of (value, index) pairs ordered before; sign-bit arithmetic instead of compares: the
                    // flag registers would chain the 128 steps
                    if (e0 < e1) {
                        const float *    a = (const float *) ac;
                        simd<float, 128> v;
                        v.template select<64, 1>(0)  = block_load<float, 64>(a, lp);
                        v.template select<64, 1>(64) = block_load<float, 64>(a + 64, lp);
                        simd<float, 16> mine = block_load<float, 16>(a + e0, lp);
                        if (sub) {
                            v    = -v;
                            mine = -mine;
                        }
                        simd<int, 16> myj = lane + e0;
                        simd<int, 64> rk  = 0;  // 4 partial counts
#pragma unroll
                        for (int i = 0; i < 128; ++i) {
                            simd<float, 16>    d  = simd<float, 16>((float) v[i]) - mine;  // < 0: mine is after value i
                            simd<int, 16>      db = d.template bit_cast_view<int>();
                            simd<int, 16>      gt = db >> 31;                              // -1: value i before mine
                            simd<uint32_t, 16> z  = simd<uint32_t, 16>(db) << 1;
                            simd<int, 16>      nz = simd<int, 16>(z | (simd<uint32_t, 16>(0u) - z)) >> 31;  // -1: d != 0
                            simd<int, 16>      ib = (simd<int, 16>(i) - myj) >> 31;        // -1: i < myj
                            simd<int, 16>      r  = rk.template select<16, 1>(16 * (i & 3));
                            rk.template select<16, 1>(16 * (i & 3)) = r - gt - (ib & ~nz);
                        }
                        simd<int, 16> rank = rk.template select<16, 1>(0) + rk.template select<16, 1>(16) + rk.template select<16, 1>(32) +
                                             rk.template select<16, 1>(48);
                        scatter<int32_t, 16>((int32_t *) dc, simd<uint32_t, 16>(rank * 4), simd<int32_t, 16>(myj));
                    }
                    break;
                }
                case VM_CONVW: {
                    // short convolution of one token with its window and state update, n channels (a multiple of 64):
                    //   out[c] = (past[3c + 0..2] . w[4c + 0..2] + cur[c] w[4c + 3] (+ cur[c]: ip0 & 4)) fp0 (+ resid[c]: ip0 & 2)
                    //   state[3c + 0..2] = past[3c + 1], past[3c + 2], cur[c]
                    // src0 cur; src1 the taps rearranged: [3 n] for the past, then [n] for cur; src2 past (ip0 & 1: + *idx * ip1
                    // bytes, idx pointer in ip8/9); state pointer in ip4/5; resid pointer in ip6/7 (ip0 & 2).
                    // Block loads and stores only: the three taps are multiplied in the stored order and added per channel.
                    if (e0 < e1) {
                        const int      cf   = (int) w[5];
                        const float    f0   = wf[16];
                        float *        d    = (float *) dc + e0;
                        const float *  cur  = (const float *) ac + e0;
                        const float *  w3   = (const float *) bc + 3 * e0;
                        const float *  wl   = (const float *) bc + 3 * n + e0;
                        const char *   pb   = cc;
                        char *         st   = (char *) (uintptr_t) (((uint64_t) w[10] << 32) | (uint64_t) w[9]);
                        const float *  rs   = (const float *) (uintptr_t) (((uint64_t) w[12] << 32) | (uint64_t) w[11]);
                        if (cf & 1) {
                            const uint32_t * ixp = (const uint32_t *) (uintptr_t) (((uint64_t) w[14] << 32) | (uint64_t) w[13]);
                            const uint32_t   row = gather<uint32_t, 1>(ixp, simd<uint32_t, 1>(0u))[0];
                            pb                   = cc + row * (uint32_t) w[6];
                        }
                        const float *       past = (const float *) pb + 3 * e0;
                        float *             snew = (float *) st + 3 * e0;
                        const simd_mask<1>  s1   = e0 + 64 < e1;
                        const simd_mask<16> fa   = simd<int, 16>(fl & FL_FWD_A) != 0;
                        const simd_mask<1>  lda  = (fl & FL_FWD_A) == 0;
                        const simd_mask<1>  ldr  = (cf & 2) != 0;
                        const float         addc = (cf & 4) ? 1.0f : 0.0f;  // + cur (the residual of the convolution)
                        simd<float, VM_W>   X = 0.0f, R = 0.0f;
                        simd<float, 208>    P = 0.0f;  // 192 and a pad for the shifted read
                        simd<float, 192>    W3 = 0.0f, S = 0.0f;
#pragma unroll
                        for (int j = 0; j < VM_W / 16; ++j) {
                            simd<float, 16> x = 0.0f;
                            x.merge(simd<float, 16>(fw.template select<16, 1>(16 * j)), fa);
                            X.template select<16, 1>(16 * j) = x;
                        }
                        X.template select<64, 1>(0)  = block_load<float, 64>(cur, lda, simd<float, 64>(X.template select<64, 1>(0)), lp);
                        X.template select<64, 1>(64) = block_load<float, 64>(cur + 64, lda & s1, simd<float, 64>(X.template select<64, 1>(64)), lp);
                        R.template select<64, 1>(0)  = block_load<float, 64>(rs + e0, ldr, simd<float, 64>(0.0f), lp);
                        R.template select<64, 1>(64) = block_load<float, 64>(rs + e0 + 64, ldr & s1, simd<float, 64>(0.0f), lp);
#pragma unroll
                        for (int h = 0; h < 2; ++h) {  // 64 channels at a time
                            const simd_mask<1> ph = h == 0 ? simd_mask<1>(1) : s1;
#pragma unroll
                            for (int i = 0; i < 3; ++i) {
                                P.template select<64, 1>(64 * i)  = block_load<float, 64>(past + 192 * h + 64 * i, ph, simd<float, 64>(0.0f), lp);
                                W3.template select<64, 1>(64 * i) = block_load<float, 64>(w3 + 192 * h + 64 * i, ph, simd<float, 64>(0.0f), lp);
                            }
                            simd<float, 64> WL = block_load<float, 64>(wl + 64 * h, ph, simd<float, 64>(0.0f), lp);
                            W3 = W3 * simd<float, 192>(P.template select<192, 1>(0));
                            simd<float, 64> o = 0.0f;
#pragma unroll
                            for (int c = 0; c < 64; ++c) {
                                o[c] = (float) W3[3 * c] + (float) W3[3 * c + 1];
                            }
#pragma unroll
                            for (int c = 0; c < 64; ++c) {
                                o[c] = (float) o[c] + (float) W3[3 * c + 2];
                            }
                            simd<float, 64> xc = X.template select<64, 1>(64 * h);
                            simd<float, 64> rv = R.template select<64, 1>(64 * h);
                            R.template select<64, 1>(64 * h) = (o + xc * (WL + addc)) * f0 + rv;
                            // the new state: the stored values one float up, cur in every third place
#pragma unroll
                            for (int i = 0; i < 12; ++i) {
                                S.template select<16, 1>(16 * i) = P.template select<16, 1>(16 * i + 1);
                            }
#pragma unroll
                            for (int c = 0; c < 64; ++c) {
                                S[3 * c + 2] = (float) xc[c];
                            }
#pragma unroll
                            for (int i = 0; i < 3; ++i) {
                                block_store<float, 64>(snew + 192 * h + 64 * i, simd<float, 64>(S.template select<64, 1>(64 * i)), ph, sp);
                            }
                        }
                        block_store<float, 64>(d, simd<float, 64>(R.template select<64, 1>(0)), sp);
                        block_store<float, 64>(d + 64, simd<float, 64>(R.template select<64, 1>(64)), s1, sp);
                        fw = R;
                    }
                    break;
                }
                case VM_SITU: {
                    // dst[e] = fp1 tanh(g fp0) sigmoid(g) fp3 tanh(u fp2), g = src0, u = src1: rows of ip0 values (a multiple
                    // of 64) every ip1 bytes, both times src2[row] (stride ip3) when ip3 != 0; dst contiguous
                    const int   rl = (int) w[5], rst = (int) w[6], pst = (int) w[8];
                    const float ib = wf[16], bb = wf[17], il = wf[18], ll = wf[19];
                    const float inv_rl = 1.0f / (float) rl;
                    const float k2 = bb * ll;
                    simd<float, VM_W> G = 0.0f, U = 0.0f;
                    for (int e = e0; e < e1; e += VM_W) {
                        const simd_mask<1> s1 = e + 64 < e1;
                        float              ps[2];
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const int          ee = e + 64 * i;
                            const int          r  = (int) (((float) ee + 0.5f) * inv_rl);
                            const int          c  = ee - r * rl;
                            const simd_mask<1> pi = i == 0 ? simd_mask<1>(1) : s1;
                            G.template select<64, 1>(64 * i) = block_load<float, 64>((const float *) (ac + r * rst) + c, pi, simd<float, 64>(0.0f), lp);
                            U.template select<64, 1>(64 * i) = block_load<float, 64>((const float *) (bc + r * rst) + c, pi, simd<float, 64>(0.0f), lp);
                            ps[i] = 1.0f;
                            if (pst) {
                                ps[i] = gather<float, 1>((const float *) (cc + r * pst), simd<uint32_t, 1>(0u))[0];
                            }
                        }
#pragma unroll
                        for (int j = 0; j < VM_W / 16; ++j) {
                            const float     pv = ps[j / 4];
                            simd<float, 16> g  = G.template select<16, 1>(16 * j) * pv;
                            simd<float, 16> u  = U.template select<16, 1>(16 * j) * pv;
                            // tanh(x) = 1 - 2 / (exp(2x) + 1), sigmoid(x) = 1 / (exp(-x) + 1)
                            simd<float, 16> eg = esimd::exp(g * (2.0f * ib));
                            simd<float, 16> eu = esimd::exp(u * (2.0f * il));
                            simd<float, 16> es = esimd::exp(-g);
                            simd<float, 16> tg = 1.0f - 2.0f / (eg + 1.0f);
                            simd<float, 16> tu = 1.0f - 2.0f / (eu + 1.0f);
                            simd<float, 16> sg = 1.0f / (es + 1.0f);
                            G.template select<16, 1>(16 * j) = (tg * sg) * (tu * k2);
                        }
                        block_store<float, 64>((float *) dc + e, simd<float, 64>(G.template select<64, 1>(0)), sp);
                        block_store<float, 64>((float *) dc + e + 64, simd<float, 64>(G.template select<64, 1>(64)), s1, sp);
                    }
                    break;
                }
                default:
                    break;
            }
          }
        }
        if constexpr (PROF) {
            if (t == 0) {
                scatter<uint64_t, 1>(prof + n_ins, simd<uint32_t, 1>(0u), simd<uint64_t, 1>(rdtsc()));
            }
        }
    }
    auto get(syclexp::properties_tag) const { return syclexp::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};
using vm_kernel = vm_kernel_t<false>;

}  // namespace ink_vm
