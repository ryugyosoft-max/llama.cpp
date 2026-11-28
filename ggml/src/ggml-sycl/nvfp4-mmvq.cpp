// [a770] NVFP4 expert mat-vec (MUL_MAT_ID with a few tokens, e.g. decode) for Alchemist.
//
// The block is 4 UE4M3 sub-block scales + 32 bytes of E2M1 nibbles (low nibbles: elements 0..7 of a 16-element
// sub-block, high nibbles: 8..15). No look-up tables: an E2M1 code s|e1e0m placed at fp16 bit 9 (sign at bit 15)
// is the fp16 value e2m1 * 2^-14, and a UE4M3 code placed at fp16 bit 7 is the fp16 value e4m3 * 2^-8, so a weight
// is fp16(code << 9) * fp16(scale << 7) * 2^22 with shifts and masks only (UE4M3 0x7F reads as 0, as in ggml).
//
// One sub-group of 16 lanes computes R rows of one expert; lane l takes the 16-element sub-blocks l, l + 16, ...
// so a sub-group load of the nibbles covers 4 consecutive blocks.

#include "nvfp4-mmvq.hpp"
#include "common.hpp"
#include "ink-fuse.hpp"

#include <cmath>
#include <vector>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace {

constexpr int NV_SG = 16;
constexpr int NV_R  = 4;  // rows per sub-group
constexpr int NV_W  = 4;  // sub-groups per work-group

// two E2M1 codes (bits 0..3 and 16..19 of t) -> two fp16 values * 2^-14, as floats
static inline sycl::float2 nv_pair(uint32_t t) {
    const uint32_t       hb = ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12);
    const sycl::half2    h  = sycl::bit_cast<sycl::half2>(hb);
    return sycl::float2((float) h[0], (float) h[1]);
}

static inline float nv_scale(uint8_t x) {
    const uint16_t hb = (uint16_t) ((uint16_t) x << 7);
    const float    f  = (float) sycl::bit_cast<sycl::half>(hb);
    return x == 0x7F ? 0.0f : f;  // * 2^8 is folded into the final factor
}

struct nv_params {
    const char *    w;        // expert 0
    const char *    x;
    const char *    ids;
    char *          dst;
    int64_t         K, N;
    int64_t         w_e;      // bytes per expert
    int64_t         w_r;      // bytes per row
    int64_t         x_e, x_t; // src1 stride per slot (0 when broadcast) and per token
    int64_t         d_e, d_t; // dst stride per slot and per token
    int64_t         ids_e, ids_t;
    int             n_slots;  // ids per token
    // the expert scale + SITU of the gate_up output instead of x (nv_pipe_kernel only, see ggml_sycl_ink_situ)
    int             situ = 0;
    const float *   sg_gate = nullptr, * sg_up = nullptr, * sg_scale = nullptr;
    int             sg_s1 = 0, sg_s2 = 0;
    float           sg_ib = 0, sg_b = 0, sg_il = 0, sg_l = 0;
    int             dbg = 0;  // GGML_SYCL_NVFP4_DBG: timing ablations (1 no arithmetic, 2 no weight loads, 4 no x loads)
};

template <int KC>
static void nv_kernel(const nv_params p, const sycl::nd_item<2> & it) {
    const sycl::sub_group sg   = it.get_sub_group();
    const int             lane = it.get_local_id(1) % NV_SG;
    const int             sgi  = it.get_local_id(1) / NV_SG;
    const int64_t         slot = it.get_group(0);
    const int64_t         t    = (int) slot / p.n_slots;  // 32-bit: 64-bit division is emulated (~thousands of cycles)
    const int64_t         e    = (int) slot % p.n_slots;
    const int64_t         row0 = ((int64_t) it.get_group(1) * NV_W + sgi) * NV_R;
    if (row0 >= p.N) {
        return;
    }
    const int32_t ex = *(const int32_t *) (p.ids + t * p.ids_t + e * p.ids_e);
    float *       y  = (float *) (p.dst + t * p.d_t + e * p.d_e);
    if (ex < 0) {
        if (lane < NV_R && row0 + lane < p.N) {
            y[row0 + lane] = 0.0f;
        }
        return;
    }
    const float * x  = (const float *) (p.x + t * p.x_t + e * p.x_e);
    const char *  wb = p.w + ex * p.w_e + row0 * p.w_r;

    float acc[NV_R] = {};
    const int nsb = KC ? KC / 16 : (int) (p.K / 16);
#pragma unroll
    for (int it_sb = 0; it_sb < (KC ? (KC / 16 + NV_SG - 1) / NV_SG : 1); ++it_sb) {
    for (int sb = lane + (KC ? it_sb * NV_SG : 0); sb < nsb; sb += (KC ? nsb : NV_SG)) {
        const int64_t blk = sb >> 2;
        const int     sub = sb & 3;
        const int          xo = (p.dbg & 4) ? 0 : sb * 16;
        const sycl::float4 x0 = *(const sycl::float4 *) (x + xo + 0);
        const sycl::float4 x1 = *(const sycl::float4 *) (x + xo + 4);
        const sycl::float4 x2 = *(const sycl::float4 *) (x + xo + 8);
        const sycl::float4 x3 = *(const sycl::float4 *) (x + xo + 12);
#pragma unroll
        for (int r = 0; r < NV_R; ++r) {
            const char *   bp = (p.dbg & 2) ? wb : wb + r * p.w_r + blk * 36;
            const float    d  = nv_scale((uint8_t) bp[sub]);
            const uint32_t q0 = *(const uint32_t *) (bp + 4 + sub * 8);      // bytes 0..3
            const uint32_t q1 = *(const uint32_t *) (bp + 4 + sub * 8 + 4);  // bytes 4..7
            if (p.dbg & 1) {
                acc[r] += d + (float) (q0 ^ q1) + x0[0] + x1[1] + x2[2] + x3[3];
                continue;
            }
            // element j < 8: low nibble of byte j; element 8 + j: high nibble of byte j
            const uint32_t l0 = q0 & 0x0F0F0F0Fu, h0 = (q0 >> 4) & 0x0F0F0F0Fu;
            const uint32_t l1 = q1 & 0x0F0F0F0Fu, h1 = (q1 >> 4) & 0x0F0F0F0Fu;
            // spread bytes b0..b3 into (b0, b1) and (b2, b3) pairs at bits 0 and 16
            auto lo2 = [](uint32_t v) { return (v & 0xFFu) | ((v & 0xFF00u) << 8); };
            auto hi2 = [](uint32_t v) { return ((v >> 16) & 0xFFu) | ((v >> 8) & 0xFF0000u); };
            const sycl::float2 a0 = nv_pair(lo2(l0)), a1 = nv_pair(hi2(l0));
            const sycl::float2 a2 = nv_pair(lo2(l1)), a3 = nv_pair(hi2(l1));
            const sycl::float2 b0 = nv_pair(lo2(h0)), b1 = nv_pair(hi2(h0));
            const sycl::float2 b2 = nv_pair(lo2(h1)), b3 = nv_pair(hi2(h1));
            // a tree, not a chain of 16: the EU issues in order and every dependent step waits ~12 ns
            const float s0 = (a0[0] * x0[0] + a0[1] * x0[1]) + (a1[0] * x0[2] + a1[1] * x0[3]);
            const float s1 = (a2[0] * x1[0] + a2[1] * x1[1]) + (a3[0] * x1[2] + a3[1] * x1[3]);
            const float s2 = (b0[0] * x2[0] + b0[1] * x2[1]) + (b1[0] * x2[2] + b1[1] * x2[3]);
            const float s3 = (b2[0] * x3[0] + b2[1] * x3[1]) + (b3[0] * x3[2] + b3[1] * x3[3]);
            acc[r] += d * ((s0 + s1) + (s2 + s3));
        }
    }
    }
    constexpr float F = 4194304.0f;  // 2^22
#pragma unroll
    for (int r = 0; r < NV_R; ++r) {
        const float v = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
        if (lane == r && row0 + r < p.N) {
            y[row0 + r] = v * F;
        }
    }
}

// ---- ESIMD variant ---------------------------------------------------------------------------------------------
// The kernel above is one scalar program per lane: every load of it becomes a gather of 16 addresses (80 per
// thread), and with everything cached and no arithmetic it still takes 27 of its 65 us. Here the same arithmetic
// (lane = sub-block of 16 weights, 16 lanes = 4 blocks = 36 dwords of a row) runs on block loads:
// - a work-group of 8 threads, R rows of one expert per thread (R x NBLK = 72 blocks: 4 rows of 1152 weights or 2 of
//   2304), all R rows loaded at once (648 dwords) and consumed 36 dwords per row per pass of a loop;
// - x is needed as pairs across the 16 sub-blocks of a pass, [pair][sub-block][2]: each pass of 256 floats is
//   transposed once per work-group (3 unzips of the 128 pairs: low index bit to the top) and shared through SLM.
namespace esimd   = sycl::ext::intel::esimd;
namespace syclexp = sycl::ext::oneapi::experimental;

constexpr esimd::properties nv_lp{ esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::cached>,
                                   esimd::alignment<4> };
constexpr esimd::properties nv_sp{ esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                   esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<4> };

template <int NBLK, int R> struct nv_esimd_kernel {
    nv_params p;
    int       nch;  // passes (as a run-time value: the loop must stay a loop)

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        using namespace esimd;
        constexpr int NCH = (NBLK + 3) / 4;  // passes of 4 blocks
        constexpr int RD  = NBLK * 9;        // dwords of a row
        slm_init<NCH * 1024>();
        const int tid  = (int) it.get_local_id(1);
        const int wg   = (int) it.get_group(1);
        const int slot = (int) it.get_group(0);
        const int tk   = slot / p.n_slots;
        const int e    = slot - tk * p.n_slots;
        const int row0 = (wg * 8 + tid) * R;
        const simd<int32_t, 1> exv = gather<int32_t, 1>((const int32_t *) (p.ids + tk * p.ids_t + e * p.ids_e), simd<uint32_t, 1>(0u));
        const float *          x   = (const float *) (p.x + tk * p.x_t + e * p.x_e);
        // the passes tid and tid + 8 of x, transposed, into SLM
#pragma unroll
        for (int u = 0; u < (NCH + 7) / 8; ++u) {
            const int c = tid + 8 * u;
            if (c < NCH) {
                simd<float, 256> v = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    v.template select<64, 1>(64 * i) = block_load<float, 64>(x + 256 * c + 64 * i, simd_mask<1>(4 * c + i < NBLK), simd<float, 64>(0.0f), nv_lp);
                }
                auto uv = v.template bit_cast_view<uint64_t>();
#pragma unroll
                for (int st = 0; st < 3; ++st) {
                    simd<uint64_t, 64> ev = uv.template select<64, 2>(0);
                    simd<uint64_t, 64> od = uv.template select<64, 2>(1);
                    uv.template select<64, 1>(0)  = ev;
                    uv.template select<64, 1>(64) = od;
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    slm_block_store<float, 64>(1024 * c + 256 * i, simd<float, 64>(v.template select<64, 1>(64 * i)));
                }
            }
        }
        barrier();
        const int ex = exv[0];
        if (row0 >= p.N) {
            return;
        }
        float * y = (float *) (p.dst + tk * p.d_t + e * p.d_e) + row0;
        if (ex < 0) {
            block_store<float, R>(y, simd<float, R>(0.0f), nv_sp);
            return;
        }
        const char * wb = (p.dbg & 2) ? p.w + (int64_t) tid * p.w_r * R : p.w + (int64_t) ex * p.w_e + (int64_t) row0 * p.w_r;
        simd<uint32_t, RD + 30> row[R];
        simd<float, 16>         acc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t * rp = (const uint32_t *) (wb + r * p.w_r);
            row[r]              = 0u;
            acc[r]              = 0.0f;
#pragma unroll
            for (int i = 0; i < RD / 64; ++i) {
                row[r].template select<64, 1>(64 * i) = block_load<uint32_t, 64>(rp + 64 * i, nv_lp);
            }
            if constexpr (RD % 64 == 34) {  // 162 = 2 x 64 + 32 + 2
                row[r].template select<32, 1>(RD - 34) = block_load<uint32_t, 32>(rp + RD - 34, nv_lp);
                row[r].template select<2, 1>(RD - 2)   = block_load<uint32_t, 2>(rp + RD - 2, nv_lp);
            } else {                        // 324 = 5 x 64 + 4
                row[r].template select<4, 1>(RD - 4) = block_load<uint32_t, 4>(rp + RD - 4, nv_lp);
            }
        }
        for (int c = 0; c < nch; ++c) {
            simd<float, 64> X[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                X[i] = slm_block_load<float, 64>(1024 * c + 256 * i);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                // the 16 sub-blocks of the pass: block b has its 4 scales in dword 9 b and its nibbles in the 8 after
                simd<uint32_t, 16> q0, q1;
                simd<uint32_t, 4>  sd;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    q0.template select<4, 1>(4 * b) = row[r].template select<4, 2>(9 * b + 1);
                    q1.template select<4, 1>(4 * b) = row[r].template select<4, 2>(9 * b + 2);
                    sd[b]                           = (uint32_t) row[r][9 * b];
                }
                simd<uint8_t, 16>  s8 = sd.template bit_cast_view<uint8_t>();
                simd<uint16_t, 16> sh = convert<uint16_t>(s8) << 7;
                simd<float, 16>    d  = convert<float>(simd<sycl::half, 16>(sh.template bit_cast_view<sycl::half>()));
                d.merge(simd<float, 16>(0.0f), s8 == (uint8_t) 0x7F);
                // element j < 8 of a sub-block: low nibble of its byte j; element 8 + j: high nibble
                simd<uint32_t, 16> nb[4];
                nb[0] = q0 & 0x0F0F0F0Fu;
                nb[1] = q1 & 0x0F0F0F0Fu;
                nb[2] = (q0 >> 4) & 0x0F0F0F0Fu;
                nb[3] = (q1 >> 4) & 0x0F0F0F0Fu;
                // pair j (elements 2 j, 2 j + 1): bytes (0, 1) and (2, 3) of nb[j / 2], as two fp16 at bits 0 and 16
                simd<float, 32> pr[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const simd<uint32_t, 16> v = nb[j >> 1];
                    simd<uint32_t, 16>       t = (j & 1) ? simd<uint32_t, 16>(((v >> 16) & 0xFFu) | ((v >> 8) & 0xFF0000u)) :
                                                           simd<uint32_t, 16>((v & 0xFFu) | ((v & 0xFF00u) << 8));
                    simd<uint32_t, 16>       hb = ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12);
                    simd<float, 32>          f  = convert<float>(simd<sycl::half, 32>(hb.template bit_cast_view<sycl::half>()));
                    pr[j] = f * simd<float, 32>(X[j >> 1].template select<32, 1>(32 * (j & 1)));
                }
                // level by level (the EU issues in order)
                pr[0] = pr[0] + pr[1];
                pr[2] = pr[2] + pr[3];
                pr[4] = pr[4] + pr[5];
                pr[6] = pr[6] + pr[7];
                pr[0] = pr[0] + pr[2];
                pr[4] = pr[4] + pr[6];
                pr[0] = pr[0] + pr[4];
                simd<float, 16> s = pr[0].template select<16, 2>(0) + pr[0].template select<16, 2>(1);
                acc[r]            = acc[r] + s * d;
                simd<uint32_t, RD - 36> rs = row[r].template select<RD - 36, 1>(36);
                row[r].template select<RD - 36, 1>(0) = rs;
            }
        }
        constexpr float F = 4194304.0f;  // 2^22
        simd<float, R>  out;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            simd<float, 8> a8 = acc[r].template select<8, 1>(0) + acc[r].template select<8, 1>(8);
            simd<float, 4> a4 = a8.template select<4, 1>(0) + a8.template select<4, 1>(4);
            out[r]            = (((float) a4[0] + (float) a4[1]) + ((float) a4[2] + (float) a4[3])) * F;
        }
        block_store<float, R>(y, out, nv_sp);
    }
    auto get(syclexp::properties_tag) const { return syclexp::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// The same arithmetic with the rows streamed: the kernel above loads all its rows first, so every thread of the
// device waits for memory at the same time and then they all compute (60 us = 11 start + 25 memory + 25 arithmetic,
// measured with GGML_SYCL_NVFP4_DBG). Here a thread holds the 36 dwords of the current pass of its R rows and the
// loads of the next pass are issued before the current one is computed: the memory works while the EUs compute.
template <int NBLK, int R, int GRF = 256, bool SITU = false> struct nv_pipe_kernel {
    nv_params p;
    int       nch;  // passes (as a run-time value: the loop must stay a loop)

    // the 36 dwords of pass c of a row; the last pass of 18 blocks has 2 blocks
    static ESIMD_INLINE esimd::simd<uint32_t, 40> load(const uint32_t * rp, bool on, bool full) {
        using namespace esimd;
        simd<uint32_t, 40> v = 0u;
        if constexpr (NBLK % 4 == 0) {
            v.template select<32, 1>(0) = block_load<uint32_t, 32>(rp, simd_mask<1>(on), simd<uint32_t, 32>(0u), nv_lp);
            v.template select<4, 1>(32) = block_load<uint32_t, 4>(rp + 32, simd_mask<1>(on), simd<uint32_t, 4>(0u), nv_lp);
        } else {
            v.template select<16, 1>(0)  = block_load<uint32_t, 16>(rp, simd_mask<1>(on), simd<uint32_t, 16>(0u), nv_lp);
            v.template select<2, 1>(16)  = block_load<uint32_t, 2>(rp + 16, simd_mask<1>(on), simd<uint32_t, 2>(0u), nv_lp);
            v.template select<16, 1>(18) = block_load<uint32_t, 16>(rp + 18, simd_mask<1>(on && full), simd<uint32_t, 16>(0u), nv_lp);
            v.template select<2, 1>(34)  = block_load<uint32_t, 2>(rp + 34, simd_mask<1>(on && full), simd<uint32_t, 2>(0u), nv_lp);
        }
        return v;
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        using namespace esimd;
        constexpr int NCH = (NBLK + 3) / 4;  // passes of 4 blocks
        slm_init<NCH * 1024>();
        const int tid  = (int) it.get_local_id(1);
        const int wg   = (int) it.get_group(1);
        const int slot = (int) it.get_group(0);
        const int tk   = slot / p.n_slots;
        const int e    = slot - tk * p.n_slots;
        const int row0 = (wg * 8 + tid) * R;
        const simd<int32_t, 1> exv = gather<int32_t, 1>((const int32_t *) (p.ids + tk * p.ids_t + e * p.ids_e), simd<uint32_t, 1>(0u));
        const float *          x   = (const float *) (p.x + tk * p.x_t + e * p.x_e);
        const int              exs = exv[0] < 0 ? 0 : exv[0];
        // the passes tid and tid + 8 of x, transposed, into SLM
#pragma unroll
        for (int u = 0; u < (NCH + 7) / 8; ++u) {
            const int c = tid + 8 * u;
            if (c < NCH) {
                simd<float, 256> v = 0.0f;
                if constexpr (SITU) {
                    const float * gp = p.sg_gate + e * p.sg_s1 + tk * p.sg_s2 + 256 * c;
                    const float * up = p.sg_up + e * p.sg_s1 + tk * p.sg_s2 + 256 * c;
                    const float   sc = gather<float, 1>(p.sg_scale + exs, simd<uint32_t, 1>(0u))[0];
                    simd<float, 64> G[4], U[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        G[i] = block_load<float, 64>(gp + 64 * i, simd_mask<1>(4 * c + i < NBLK), simd<float, 64>(0.0f), nv_lp);
                        U[i] = block_load<float, 64>(up + 64 * i, simd_mask<1>(4 * c + i < NBLK), simd<float, 64>(0.0f), nv_lp);
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const simd<float, 64> gx = G[i] * sc, ux = U[i] * sc;
                        const simd<float, 64> t1 = 1.0f - 2.0f / (esimd::exp(gx * (2.0f * p.sg_ib)) + 1.0f);
                        const simd<float, 64> t2 = 1.0f - 2.0f / (esimd::exp(ux * (2.0f * p.sg_il)) + 1.0f);
                        const simd<float, 64> sg = 1.0f / (1.0f + esimd::exp(-gx));
                        v.template select<64, 1>(64 * i) = (t1 * p.sg_b) * sg * (t2 * p.sg_l);
                    }
                } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    v.template select<64, 1>(64 * i) = block_load<float, 64>(x + 256 * c + 64 * i, simd_mask<1>(4 * c + i < NBLK), simd<float, 64>(0.0f), nv_lp);
                }
                }
                auto uv = v.template bit_cast_view<uint64_t>();
#pragma unroll
                for (int st = 0; st < 3; ++st) {
                    simd<uint64_t, 64> ev = uv.template select<64, 2>(0);
                    simd<uint64_t, 64> od = uv.template select<64, 2>(1);
                    uv.template select<64, 1>(0)  = ev;
                    uv.template select<64, 1>(64) = od;
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    slm_block_store<float, 64>(1024 * c + 256 * i, simd<float, 64>(v.template select<64, 1>(64 * i)));
                }
            }
        }
        const int    ex0 = exv[0];
        const int    ex  = ex0 < 0 ? 0 : ex0;
        const bool   in  = row0 < p.N;
        const char * wb  = (p.dbg & 2) ? p.w + (int64_t) tid * p.w_r * R : p.w + (int64_t) ex * p.w_e + (int64_t) row0 * p.w_r;
        simd<uint32_t, 40> cur[R], nxt[R];
        simd<float, 16>    acc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            cur[r] = load((const uint32_t *) (wb + r * p.w_r), in, NCH > 1 || NBLK % 4 == 0);
            acc[r] = 0.0f;
        }
        barrier();
        if (!in) {
            return;
        }
        float * y = (float *) (p.dst + tk * p.d_t + e * p.d_e) + row0;
        if (ex0 < 0) {
            block_store<float, R>(y, simd<float, R>(0.0f), nv_sp);
            return;
        }
        for (int c = 0; c < nch; ++c) {
            const bool more = c + 1 < nch;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                nxt[r] = load((const uint32_t *) (wb + r * p.w_r) + 36 * (c + 1), more, c + 2 < NCH || NBLK % 4 == 0);
            }
            simd<float, 64> X[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                X[i] = slm_block_load<float, 64>(1024 * c + 256 * i);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                // the 16 sub-blocks of the pass: block b has its 4 scales in dword 9 b and its nibbles in the 8 after
                simd<uint32_t, 16> q0, q1;
                simd<uint32_t, 4>  sd;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    q0.template select<4, 1>(4 * b) = cur[r].template select<4, 2>(9 * b + 1);
                    q1.template select<4, 1>(4 * b) = cur[r].template select<4, 2>(9 * b + 2);
                    sd[b]                           = (uint32_t) cur[r][9 * b];
                }
                simd<uint8_t, 16>  s8 = sd.template bit_cast_view<uint8_t>();
                simd<uint16_t, 16> sh = convert<uint16_t>(s8) << 7;
                simd<float, 16>    d  = convert<float>(simd<sycl::half, 16>(sh.template bit_cast_view<sycl::half>()));
                d.merge(simd<float, 16>(0.0f), s8 == (uint8_t) 0x7F);
                simd<uint32_t, 16> nb[4];
                nb[0] = q0 & 0x0F0F0F0Fu;
                nb[1] = q1 & 0x0F0F0F0Fu;
                nb[2] = (q0 >> 4) & 0x0F0F0F0Fu;
                nb[3] = (q1 >> 4) & 0x0F0F0F0Fu;
                simd<float, 32> pr[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const simd<uint32_t, 16> v = nb[j >> 1];
                    simd<uint32_t, 16>       t = (j & 1) ? simd<uint32_t, 16>(((v >> 16) & 0xFFu) | ((v >> 8) & 0xFF0000u)) :
                                                           simd<uint32_t, 16>((v & 0xFFu) | ((v & 0xFF00u) << 8));
                    simd<uint32_t, 16>       hb = ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12);
                    simd<float, 32>          f  = convert<float>(simd<sycl::half, 32>(hb.template bit_cast_view<sycl::half>()));
                    pr[j] = f * simd<float, 32>(X[j >> 1].template select<32, 1>(32 * (j & 1)));
                }
                pr[0] = pr[0] + pr[1];
                pr[2] = pr[2] + pr[3];
                pr[4] = pr[4] + pr[5];
                pr[6] = pr[6] + pr[7];
                pr[0] = pr[0] + pr[2];
                pr[4] = pr[4] + pr[6];
                pr[0] = pr[0] + pr[4];
                simd<float, 16> s = pr[0].template select<16, 2>(0) + pr[0].template select<16, 2>(1);
                acc[r]            = acc[r] + s * d;
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                cur[r] = nxt[r];
            }
        }
        constexpr float F = 4194304.0f;  // 2^22
        simd<float, R>  out;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            simd<float, 8> a8 = acc[r].template select<8, 1>(0) + acc[r].template select<8, 1>(8);
            simd<float, 4> a4 = a8.template select<4, 1>(0) + a8.template select<4, 1>(4);
            out[r]            = (((float) a4[0] + (float) a4[1]) + ((float) a4[2] + (float) a4[3])) * F;
        }
        block_store<float, R>(y, out, nv_sp);
    }
    auto get(syclexp::properties_tag) const { return syclexp::properties{ sycl::ext::intel::experimental::grf_size<GRF> }; }
};

}  // namespace

static bool nvfp4_mmvq_id_impl(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    static const bool off = getenv("GGML_SYCL_NVFP4_MMVQ") && atoi(getenv("GGML_SYCL_NVFP4_MMVQ")) == 0;
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    if (src0->extra && ((const ggml_tensor_extra_gpu *) src0->extra)->optimized_feature.reorder) {
        return false;
    }
    if (off || src0->type != GGML_TYPE_NVFP4 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        ids->type != GGML_TYPE_I32 || ids->ne[1] > 8 || src0->ne[0] % 64 != 0 || src0->ne[1] % NV_R != 0 ||
        src1->nb[0] != sizeof(float) || src1->ne[0] != src0->ne[0] || src0->nb[1] % 4 != 0 ||
        (src1->ne[1] != 1 && src1->ne[1] != ids->ne[0]) || src1->ne[2] != ids->ne[1] || dst->ne[0] != src0->ne[1] ||
        (src1->nb[1] % 16) != 0 || (src1->nb[2] % 16) != 0 || ((uintptr_t) src1->data % 16) != 0) {
        return false;
    }
    nv_params p{};
    p.w       = (const char *) src0->data;
    p.x       = (const char *) src1->data;
    p.ids     = (const char *) ids->data;
    p.dst     = (char *) dst->data;
    p.K       = src0->ne[0];
    p.N       = src0->ne[1];
    p.w_e     = src0->nb[2];
    p.w_r     = src0->nb[1];
    p.x_e     = src1->ne[1] == 1 ? 0 : src1->nb[1];
    p.x_t     = src1->nb[2];
    p.d_e     = dst->nb[1];
    p.d_t     = dst->nb[2];
    p.ids_e   = ids->nb[0];
    p.ids_t   = ids->nb[1];
    p.n_slots = (int) ids->ne[0];
    {
        static const int dbg = getenv("GGML_SYCL_NVFP4_DBG") ? atoi(getenv("GGML_SYCL_NVFP4_DBG")) : 0;
        p.dbg = dbg;
    }

    const int64_t n_slots = ids->ne[0] * ids->ne[1];
    {   // [a770] the ESIMD kernel: rows of 1152 or 2304 weights; GGML_SYCL_NVFP4_ESIMD=0 turns it off, =2 compares it
        // with the kernel below (direct mode only)
        static const int mode = getenv("GGML_SYCL_NVFP4_ESIMD") ? atoi(getenv("GGML_SYCL_NVFP4_ESIMD")) : 1;
        static const int r_env = getenv("GGML_SYCL_NVFP4_R") ? atoi(getenv("GGML_SYCL_NVFP4_R")) : 0;
        static const int pipe  = getenv("GGML_SYCL_NVFP4_PIPE") ? atoi(getenv("GGML_SYCL_NVFP4_PIPE")) : 2;
        const int        R     = r_env ? r_env : pipe == 1 ? 4 : pipe == 2 ? 2 : p.K == 1152 ? 4 : 2;
        if (mode && g_ggml_sycl_enable_esimd && (p.K == 1152 || p.K == 2304) && p.N % (8 * R) == 0 && src0->nb[1] == (size_t) (p.K / 64 * 36) &&
            ((uintptr_t) src0->data % 4) == 0 && src0->nb[2] % 4 == 0 && dst->nb[0] == sizeof(float) && ((uintptr_t) dst->data % 4) == 0 &&
            ids->nb[0] % 4 == 0 && ids->nb[1] % 4 == 0 && p.N * p.w_r < ((int64_t) 1 << 31) && (R == 2 || R == 4 || R == 8 || (R == 1 && pipe == 2 && p.K == 1152)) &&
            (pipe == 1 || R <= (p.K == 1152 ? 4 : 2))) {
            const sycl::nd_range<2> nr(sycl::range<2>(n_slots, (size_t) (p.N / R)), sycl::range<2>(1, 8));
            ggml_sycl_ink_situ & SI = g_ink_situ;
            if (SI.active && SI.out == src1 && pipe == 2 && R == 2 && SI.ne0 == p.K && SI.s1 < (1 << 30) && SI.s2 < (1 << 30)) {
                p.situ     = 1;
                p.sg_gate  = SI.gate;
                p.sg_up    = SI.up;
                p.sg_scale = SI.scale;
                p.sg_s1    = (int) SI.s1;
                p.sg_s2    = (int) SI.s2;
                p.sg_ib = SI.ib; p.sg_b = SI.b; p.sg_il = SI.il; p.sg_l = SI.l;
                SI.active  = false;
                if (mode == 2) {
                    SI.active = true;  // the check below needs src1 too: flushed after the fused launch
                }
            } else {
                ggml_sycl_ink_situ_flush(ctx);
            }
            auto launch = [&](const nv_params & q) {
                const int n18 = (q.dbg & 1) ? 0 : 5, n36 = (q.dbg & 1) ? 0 : 9;
                if (pipe == 2 && q.situ) {
                    if (q.K == 1152) {
                        return ctx.stream()->parallel_for(nr, nv_pipe_kernel<18, 2, 128, true>{ q, n18 });
                    }
                    return ctx.stream()->parallel_for(nr, nv_pipe_kernel<36, 2, 128, true>{ q, n36 });
                }
                if (pipe == 2) {  // 128 registers: twice the threads per EU
                    if (q.K == 1152) {
                        if (R == 1) {
                            return ctx.stream()->parallel_for(nr, nv_pipe_kernel<18, 1, 128>{ q, n18 });
                        }
                        return R == 2 ? ctx.stream()->parallel_for(nr, nv_pipe_kernel<18, 2, 128>{ q, n18 }) :
                                        ctx.stream()->parallel_for(nr, nv_pipe_kernel<18, 4, 128>{ q, n18 });
                    }
                    return ctx.stream()->parallel_for(nr, nv_pipe_kernel<36, 2, 128>{ q, n36 });
                }
                if (pipe) {
                    if (q.K == 1152) {
                        return R == 2 ? ctx.stream()->parallel_for(nr, nv_pipe_kernel<18, 2>{ q, n18 }) :
                               R == 4 ? ctx.stream()->parallel_for(nr, nv_pipe_kernel<18, 4>{ q, n18 }) :
                                        ctx.stream()->parallel_for(nr, nv_pipe_kernel<18, 8>{ q, n18 });
                    }
                    return R == 2 ? ctx.stream()->parallel_for(nr, nv_pipe_kernel<36, 2>{ q, n36 }) :
                           R == 4 ? ctx.stream()->parallel_for(nr, nv_pipe_kernel<36, 4>{ q, n36 }) :
                                    ctx.stream()->parallel_for(nr, nv_pipe_kernel<36, 8>{ q, n36 });
                }
                if (q.K == 1152) {
                    return R == 2 ? ctx.stream()->parallel_for(nr, nv_esimd_kernel<18, 2>{ q, n18 }) :
                                    ctx.stream()->parallel_for(nr, nv_esimd_kernel<18, 4>{ q, n18 });
                }
                return ctx.stream()->parallel_for(nr, nv_esimd_kernel<36, 2>{ q, n36 });
            };
            if (mode != 2) {
                launch(p);
                return true;
            }
            // both kernels: the ESIMD one into a copy
            const size_t       nb = ggml_nbytes(dst);
            std::vector<float> a(nb / 4), b(nb / 4);
            ggml_sycl_pool_alloc<char> tmp(ctx.pool(), nb);
            nv_params                  q = p;
            q.dst                        = tmp.get();
            launch(q).wait();
            if (p.situ) {
                ggml_sycl_ink_situ_flush(ctx);
                p.situ = 0;
            }
            ctx.stream()->memcpy(a.data(), tmp.get(), nb).wait();
            const int64_t n_wg2 = (p.N + NV_W * NV_R - 1) / (NV_W * NV_R);
            ctx.stream()->parallel_for(sycl::nd_range<2>(sycl::range<2>(n_slots, n_wg2 * NV_W * NV_SG), sycl::range<2>(1, NV_W * NV_SG)),
                                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(NV_SG)]] {
                                           if (p.K == 2304) {
                                               nv_kernel<2304>(p, it);
                                           } else {
                                               nv_kernel<1152>(p, it);
                                           }
                                       }).wait();
            ctx.stream()->memcpy(b.data(), dst->data, nb).wait();
            double        worst = 0, sd2 = 0, sr2 = 0;
            static long   n = 0, bad = 0;
            for (size_t k = 0; k < a.size(); ++k) {
                worst = std::max(worst, std::fabs((double) a[k] - b[k]) / std::max(1.0, std::fabs((double) b[k])));
                sd2 += ((double) a[k] - b[k]) * ((double) a[k] - b[k]);
                sr2 += (double) b[k] * b[k];
            }
            const double rel = std::sqrt(sd2 / std::max(sr2, 1e-30));
            n++;
            bad += !(rel <= 1e-5);
            if (!(rel <= 1e-5) || n % 100 == 0) {
                fprintf(stderr, "nvfp4 esimd check: K %lld: worst %.3g, rms %.2e of the reference (%ld checked, %ld differ)\n", (long long) p.K, worst,
                        rel, n, bad);
            }
            return true;
        }
    }
    ggml_sycl_ink_situ_flush(ctx);  // this kernel reads x
    const int64_t n_wg    = (p.N + NV_W * NV_R - 1) / (NV_W * NV_R);
    ctx.stream()->parallel_for(
        sycl::nd_range<2>(sycl::range<2>(n_slots, n_wg * NV_W * NV_SG), sycl::range<2>(1, NV_W * NV_SG)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(NV_SG)]] {
            if (p.K == 2304) {
                nv_kernel<2304>(p, it);
            } else if (p.K == 1152) {
                nv_kernel<1152>(p, it);
            } else {
                nv_kernel<0>(p, it);
            }
        });
    return true;
}

bool ggml_sycl_nvfp4_mmvq_id(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const bool done = nvfp4_mmvq_id_impl(ctx, dst);
    if (!done || g_ink_situ.out == dst->src[1]) {
        ggml_sycl_ink_situ_flush(ctx);  // another kernel reads src1 (or a path above did not take the SITU)
    }
    return done;
}

// [a770] f32 weights x a few f32 columns (Inkling 2 loop controls: 4608x64 and 64x2304 per control, 96 per token).
// The generic f32 path was ~25 us per call; one sub-group per row (K >= 256) or one lane per row (small K).
bool ggml_sycl_f32_gemv(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                        ggml_tensor * dst) {
    static const bool off = getenv("GGML_SYCL_F32_GEMV") && atoi(getenv("GGML_SYCL_F32_GEMV")) == 0;
    const int64_t     K     = src0->ne[0];
    const int64_t     N     = src0->ne[1];
    const int64_t     ncols = src1->ne[1] * src1->ne[2] * src1->ne[3];
    const bool        bf16  = src0->type == GGML_TYPE_BF16;
    if (off || (src0->type != GGML_TYPE_F32 && !bf16) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(src0) || src0->ne[2] != 1 || src0->ne[3] != 1 || ncols > 8 || K % 4 != 0 ||
        src1->ne[0] != K || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst) ||
        ((uintptr_t) src0->data % 16) != 0 || ((uintptr_t) src1->data % 16) != 0) {
        return false;
    }
    const void *  w  = src0->data;
    const float * x  = (const float *) src1->data;
    float *       y  = (float *) dst->data;
    const int     nc = (int) ncols;
    // one work-group of WG work-items per row, the 4-value groups of the row spread over it
    const int     K4 = (int) (K / 4);
    const int     WG = K4 >= 512 ? 256 : 16;
    auto launch = [&](auto bf_tag) {
        constexpr bool BF = decltype(bf_tag)::value;
        ctx.stream()->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> red(sycl::range<1>(8 * 16), cgh);
            cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(N * WG), sycl::range<1>(WG)),
                             [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int64_t r    = it.get_group(0);
                const int     tid  = it.get_local_id(0);
                float         acc[8] = {};
                for (int k = tid; k < K4; k += WG) {
                    sycl::float4 wv;
                    if constexpr (BF) {
                        const sycl::uint2 u  = ((const sycl::uint2 *) ((const uint16_t *) w + r * K))[k];
                        const uint32_t    u0 = u.x(), u1 = u.y();
                        wv = sycl::float4(sycl::bit_cast<float>(u0 << 16), sycl::bit_cast<float>(u0 & 0xFFFF0000u),
                                          sycl::bit_cast<float>(u1 << 16), sycl::bit_cast<float>(u1 & 0xFFFF0000u));
                    } else {
                        wv = ((const sycl::float4 *) ((const float *) w + r * K))[k];
                    }
                    for (int c = 0; c < nc; ++c) {
                        const sycl::float4 xv = ((const sycl::float4 *) (x + c * K))[k];
                        acc[c] += wv[0] * xv[0] + wv[1] * xv[1] + wv[2] * xv[2] + wv[3] * xv[3];
                    }
                }
                const sycl::sub_group sg = it.get_sub_group();
                for (int c = 0; c < nc; ++c) {
                    acc[c] = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
                }
                if (WG == 16) {
                    if (tid < nc) {
                        float v = 0.0f;
                        for (int c = 0; c < nc; ++c) {
                            v = c == tid ? acc[c] : v;
                        }
                        y[tid * N + r] = v;
                    }
                    return;
                }
                const int sgi = tid / 16;
                if (tid % 16 == 0) {
                    for (int c = 0; c < nc; ++c) {
                        red[c * 16 + sgi] = acc[c];
                    }
                }
                sycl::group_barrier(it.get_group());
                if (tid < nc) {
                    float v = 0.0f;
                    for (int j = 0; j < WG / 16; ++j) {
                        v += red[tid * 16 + j];
                    }
                    y[tid * N + r] = v;
                }
            });
        });
    };
    if (bf16) {
        launch(std::true_type{});
    } else {
        launch(std::false_type{});
    }
    return true;
}

// [a770] f32 x f32 mat-mul with a tiny side (Inkling 2: the relative-bias table, K = 16, and the depth-mix
// scores / weighted sums the mix fusion did not take, M and N up to 16 per token). dst[i, j, b] =
// sum_k src0[k, i, b0] src1[k, j, b] with src0 broadcast over the batch dims. One work-item per output
// for K <= 32, one sub-group per output for small M and N.
// [a770] y[i, c] = sum_k a[k, i] b[k, c] (- s[c]) for K = 16 and one matrix a of M <= 2048 rows (Inkling 2: the
// relative-bias table, M = 1025, minus the sink logit of each query and head). A work-group of 256 keeps R rows
// of a per work-item in registers and walks TB_C columns; b and s are read once per column (uniform), y is
// written in rows of 256 consecutive floats. The one-output-per-item kernel below gathered a and b for every
// output: 2.4 ms per 1025 x 24 x 1024 table, this one is bound by its 100 MB of writes.
namespace {
constexpr int TB_WG = 256;
constexpr int TB_C  = 8;
template <int R>
static void f32_k16_rows_launch(sycl::queue & q, const char * a, int64_t a1, int M, const char * b, int64_t b1,
                                int64_t b2, int N, int B2, const char * s, int64_t s1, int64_t s2, float * y) {
    const int     ncol = N * B2;
    const int     nwg  = (ncol + TB_C - 1) / TB_C;
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) nwg * TB_WG), sycl::range<1>(TB_WG)),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int lid = it.get_local_id(0);
        const int c0  = it.get_group(0) * TB_C;
        sycl::float4 ar[R][4];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int i = lid + r * TB_WG;
            const sycl::float4 * ap = (const sycl::float4 *) (a + (size_t) (i < M ? i : 0) * a1);
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                ar[r][v] = ap[v];
            }
        }
        const int c1 = c0 + TB_C < ncol ? c0 + TB_C : ncol;
        for (int c = c0; c < c1; ++c) {
            const int i2 = c / N;
            const int j  = c - i2 * N;
            const sycl::float4 * bp = (const sycl::float4 *) (b + (size_t) j * b1 + (size_t) i2 * b2);
            const sycl::float4   bv0 = bp[0], bv1 = bp[1], bv2 = bp[2], bv3 = bp[3];
            const float          sv  = s ? *(const float *) (s + (size_t) j * s1 + (size_t) i2 * s2) : 0.0f;
            float * yc = y + (size_t) c * M;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int    i = lid + r * TB_WG;
                sycl::float4 t = ar[r][0] * bv0;
                t += ar[r][1] * bv1;
                t += ar[r][2] * bv2;
                t += ar[r][3] * bv3;
                if (i < M) {
                    yc[i] = ((t.x() + t.y()) + (t.z() + t.w())) - sv;
                }
            }
        }
    });
}
}  // namespace

bool ggml_sycl_f32_k16_rows(sycl::queue & q, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * sub,
                            float * y) {
    static const bool off = getenv("GGML_SYCL_F32_K16") && atoi(getenv("GGML_SYCL_F32_K16")) == 0;
    if (off || src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || src0->ne[0] != 16 || src1->ne[0] != 16 ||
        src0->nb[0] != 4 || src1->nb[0] != 4 || src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[3] != 1 ||
        src0->ne[1] > 8 * TB_WG || src0->nb[1] % 16 || src1->nb[1] % 16 || src1->nb[2] % 16 ||
        (uintptr_t) src0->data % 16 || (uintptr_t) src1->data % 16 || src1->ne[1] * src1->ne[2] > INT32_MAX) {
        return false;
    }
    if (sub && (sub->type != GGML_TYPE_F32 || sub->ne[0] != 1 || sub->ne[1] != src1->ne[1] || sub->ne[2] != src1->ne[2] ||
                sub->ne[3] != 1)) {
        return false;
    }
    if (!y) {
        return true;  // check only
    }
    const int M = (int) src0->ne[1], N = (int) src1->ne[1], B2 = (int) src1->ne[2];
    const char *  s  = sub ? (const char *) sub->data : nullptr;
    const int64_t s1 = sub ? sub->nb[1] : 0, s2 = sub ? sub->nb[2] : 0;
    const int     R  = (M + TB_WG - 1) / TB_WG;
    auto go = [&](auto rc) {
        f32_k16_rows_launch<decltype(rc)::value>(q, (const char *) src0->data, src0->nb[1], M, (const char *) src1->data,
                                                 src1->nb[1], src1->nb[2], N, B2, s, s1, s2, y);
    };
    switch (R) {
        case 1: go(std::integral_constant<int, 1>{}); break;
        case 2: go(std::integral_constant<int, 2>{}); break;
        case 3: go(std::integral_constant<int, 3>{}); break;
        case 4: go(std::integral_constant<int, 4>{}); break;
        case 5: go(std::integral_constant<int, 5>{}); break;
        case 6: go(std::integral_constant<int, 6>{}); break;
        case 7: go(std::integral_constant<int, 7>{}); break;
        default: go(std::integral_constant<int, 8>{}); break;
    }
    return true;
}

bool ggml_sycl_f32_small_mm(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                            ggml_tensor * dst) {
    static const bool off = getenv("GGML_SYCL_F32_SMALL") && atoi(getenv("GGML_SYCL_F32_SMALL")) == 0;
    if (off || src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        src0->nb[0] != 4 || src1->nb[0] != 4 || !ggml_is_contiguous(dst) || src0->ne[0] != src1->ne[0] ||
        src1->ne[2] % src0->ne[2] != 0 || src1->ne[3] % src0->ne[3] != 0) {
        return false;
    }
    const int64_t K = src0->ne[0], M = src0->ne[1], N = src1->ne[1];
    const int64_t B2 = src1->ne[2], B3 = src1->ne[3];
    const bool    tinyK  = K <= 32;
    const bool    tinyMN = M <= 16 && N <= 16 && K >= 64;
    if (!tinyK && !tinyMN) {
        return false;
    }
    const char *  a  = (const char *) src0->data;
    const char *  b  = (const char *) src1->data;
    float *       y  = (float *) dst->data;
    const int64_t a1 = src0->nb[1], a2 = src0->nb[2], a3 = src0->nb[3];
    const int64_t b1 = src1->nb[1], b2 = src1->nb[2], b3 = src1->nb[3];
    const int64_t r2 = B2 / src0->ne[2], r3 = B3 / src0->ne[3];
    const int64_t nout = M * N * B2 * B3;
    if (tinyK && M >= 256 && ggml_sycl_f32_k16_rows(*ctx.stream(), src0, src1, nullptr, y)) {
        return true;
    }
    if (tinyK) {
        const int Ki = (int) K;
        ctx.stream()->parallel_for(sycl::range<1>(nout), [=](sycl::id<1> id) {
            int64_t       o  = id[0];
            const int64_t i  = (int) o % (int) M; o = (int) o / (int) M;
            const int64_t j  = (int) o % (int) N; o = (int) o / (int) N;
            const int64_t i2 = (int) o % (int) B2;
            const int64_t i3 = (int) o / (int) B2;
            const float * ap = (const float *) (a + i * a1 + (i2 / r2) * a2 + (i3 / r3) * a3);
            const float * bp = (const float *) (b + j * b1 + i2 * b2 + i3 * b3);
            float         s  = 0.0f;
            for (int k = 0; k < Ki; ++k) {
                s += ap[k] * bp[k];
            }
            y[id[0]] = s;
        });
    } else {
        ctx.stream()->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(nout * 16), sycl::range<1>(16)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                int64_t       o  = it.get_group(0);
                const int     ln = it.get_local_id(0);
                const int64_t i  = (int) o % (int) M; o = (int) o / (int) M;
                const int64_t j  = (int) o % (int) N; o = (int) o / (int) N;
                const int64_t i2 = (int) o % (int) B2;
                const int64_t i3 = (int) o / (int) B2;
                const float * ap = (const float *) (a + i * a1 + (i2 / r2) * a2 + (i3 / r3) * a3);
                const float * bp = (const float *) (b + j * b1 + i2 * b2 + i3 * b3);
                float         s  = 0.0f;
                for (int64_t k = ln; k < K; k += 16) {
                    s += ap[k] * bp[k];
                }
                s = sycl::reduce_over_group(it.get_sub_group(), s, sycl::plus<float>());
                if (ln == 0) {
                    y[it.get_group(0)] = s;
                }
            });
    }
    return true;
}

// [a770] IQ3_XXS expert mat-vec for a few tokens. A block (256 values, 98 bytes, only 2-byte aligned) is d, 64
// grid indices (4 values each) and 8 dwords of scales and signs, one per 32-value sub-block: bits 0..27 are four
// 7-bit sign codes (the 8th sign is the parity of the 7, which is what ksigns_iq2xs tabulates), bits 28..31 the
// scale. One sub-group of 16 lanes computes R rows of one expert; lane l takes the sub-blocks l, l + 16, ...;
// the grid (1 KiB) is staged in SLM per work-group. Signs are applied by flipping the float sign bit.
namespace {
constexpr int IQ_R = 2;  // rows per sub-group
constexpr int IQ_W = 4;  // sub-groups per work-group

struct iq3_params {
    const char * w;
    const char * x;
    const char * ids;
    char *       dst;
    int64_t      K, N, w_e, w_r, x_e, x_t, d_e, d_t, ids_e, ids_t;
    int          n_slots;
};

static inline float iq_signed(uint32_t byte, uint32_t neg) {
    return sycl::bit_cast<float>(sycl::bit_cast<uint32_t>((float) byte) ^ (neg << 31));
}

template <int R>
static void iq3_kernel(const iq3_params p, const sycl::nd_item<2> & it, uint32_t * grid) {
    for (int i = it.get_local_id(1); i < 256; i += IQ_W * 16) {
        grid[i] = iq3xxs_grid[i];
    }
    sycl::group_barrier(it.get_group());
    const sycl::sub_group sg   = it.get_sub_group();
    const int             lane = it.get_local_id(1) % 16;
    const int             sgi  = it.get_local_id(1) / 16;
    const int             slot = it.get_group(0);
    const int             t    = slot / p.n_slots;
    const int             e    = slot % p.n_slots;
    const int             row0 = (it.get_group(1) * IQ_W + sgi) * R;
    if (row0 >= p.N) {
        return;
    }
    const int32_t ex = *(const int32_t *) (p.ids + t * p.ids_t + e * p.ids_e);
    float *       y  = (float *) (p.dst + t * p.d_t + e * p.d_e);
    if (ex < 0) {
        if (lane < R && row0 + lane < p.N) {
            y[row0 + lane] = 0.0f;
        }
        return;
    }
    const float *    x    = (const float *) (p.x + t * p.x_t + e * p.x_e);
    // one 64-bit base for the R rows, 32-bit offsets (in 2-byte units) after it
    const uint16_t * base = (const uint16_t *) (p.w + (int64_t) ex * p.w_e + (int64_t) row0 * p.w_r);
    const uint32_t   rs   = (uint32_t) (p.w_r / 2);

    float     acc[R] = {};
    const int nsb    = (int) (p.K / 32);
    for (int sb = lane; sb < nsb; sb += 16) {
        const uint32_t bo = (uint32_t) (sb >> 3) * 49u;  // block offset, 98 bytes = 49 halves
        const uint32_t ib = (uint32_t) (sb & 7);
        uint32_t       aux[R];
        float          db[R], s[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t o = r * rs + bo;
            aux[r] = (uint32_t) base[o + 33 + 2 * ib] | ((uint32_t) base[o + 34 + 2 * ib] << 16);
            db[r]  = (float) sycl::bit_cast<sycl::half>(base[o]) * (0.5f + (float) (aux[r] >> 28)) * 0.5f;
            s[r]   = 0.0f;
        }
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const sycl::float4 x0 = *(const sycl::float4 *) (x + sb * 32 + 8 * l);
            const sycl::float4 x1 = *(const sycl::float4 *) (x + sb * 32 + 8 * l + 4);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t s7    = (aux[r] >> (7 * l)) & 127u;
                const uint32_t signs = s7 | ((sycl::popcount(s7) & 1u) << 7);
                const uint32_t ij    = base[r * rs + bo + 1 + 4 * ib + l];
                const uint32_t g1    = grid[ij & 0xFF];
                const uint32_t g2    = grid[ij >> 8];
                float          v     = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v += iq_signed((g1 >> (8 * j)) & 0xFF, (signs >> j) & 1u) * x0[j];
                    v += iq_signed((g2 >> (8 * j)) & 0xFF, (signs >> (4 + j)) & 1u) * x1[j];
                }
                s[r] += v;
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            acc[r] += db[r] * s[r];
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
        if (lane == r && row0 + r < p.N) {
            y[row0 + r] = v;
        }
    }
}
}  // namespace

bool ggml_sycl_iq3xxs_mmvq_id(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    static const bool off = getenv("GGML_SYCL_IQ3_MMVQ") && atoi(getenv("GGML_SYCL_IQ3_MMVQ")) == 0;  // 1: v1, 2 (default): v2
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    if (src0->extra && ((const ggml_tensor_extra_gpu *) src0->extra)->optimized_feature.reorder) {
        return false;  // the planar (reordered) layout is not read here
    }
    if (off || src0->type != GGML_TYPE_IQ3_XXS || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        ids->type != GGML_TYPE_I32 || ids->ne[1] > 8 || src0->ne[0] % 256 != 0 || src0->ne[1] % IQ_R != 0 ||
        src1->nb[0] != sizeof(float) || src1->ne[0] != src0->ne[0] ||
        (src1->ne[1] != 1 && src1->ne[1] != ids->ne[0]) || src1->ne[2] != ids->ne[1] || dst->ne[0] != src0->ne[1] ||
        (src1->nb[1] % 16) != 0 || (src1->nb[2] % 16) != 0 || ((uintptr_t) src1->data % 16) != 0) {
        return false;
    }
    iq3_params p{};
    p.w = (const char *) src0->data; p.x = (const char *) src1->data; p.ids = (const char *) ids->data;
    p.dst = (char *) dst->data;
    p.K = src0->ne[0]; p.N = src0->ne[1]; p.w_e = src0->nb[2]; p.w_r = src0->nb[1];
    p.x_e = src1->ne[1] == 1 ? 0 : src1->nb[1]; p.x_t = src1->nb[2];
    p.d_e = dst->nb[1]; p.d_t = dst->nb[2]; p.ids_e = ids->nb[0]; p.ids_t = ids->nb[1];
    p.n_slots = (int) ids->ne[0];
    const int64_t n_slots = ids->ne[0] * ids->ne[1];
    const int64_t n_wg    = (p.N + IQ_W * IQ_R - 1) / (IQ_W * IQ_R);
    ctx.stream()->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> grid(sycl::range<1>(256), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(n_slots, n_wg * IQ_W * 16), sycl::range<2>(1, IQ_W * 16)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                iq3_kernel<IQ_R>(p, it, grid.get_multi_ptr<sycl::access::decorated::no>().get());
            });
    });
    return true;
}

// [a770] IQ3_XXS expert mat-vec, v2: the 8 rows of a work-group are contiguous in the expert (8 x 882 bytes for
// K = 2304), so the work-group first copies them to SLM with aligned 16-byte loads, then decodes from SLM, where
// the 2-byte alignment of the 98-byte blocks costs nothing. 8 lanes per row, each takes every 8th sub-block.
namespace {
constexpr int IQ2_WG   = 64;
constexpr int IQ2_ROWS = 8;

static void iq3_slm_kernel(const iq3_params p, const sycl::nd_item<2> & it, uint32_t * grid, uint8_t * wsl) {
    const int tid  = it.get_local_id(1);
    for (int i = tid; i < 256; i += IQ2_WG) {
        grid[i] = iq3xxs_grid[i];
    }
    const int slot = it.get_group(0);
    const int t    = slot / p.n_slots;
    const int e    = slot % p.n_slots;
    const int row0 = it.get_group(1) * IQ2_ROWS;
    const int32_t ex = *(const int32_t *) (p.ids + t * p.ids_t + e * p.ids_e);
    float *       y  = (float *) (p.dst + t * p.d_t + e * p.d_e);
    if (ex < 0) {
        if (tid < IQ2_ROWS) {
            y[row0 + tid] = 0.0f;
        }
        return;
    }
    // copy rows [row0, row0 + 8) to SLM: aligned 16-byte loads from the 16-byte boundary below their start
    const uint8_t *  src   = (const uint8_t *) p.w + (int64_t) ex * p.w_e + (int64_t) row0 * p.w_r;
    const uintptr_t  a16   = (uintptr_t) src & ~(uintptr_t) 15;
    const int        sh    = (int) ((uintptr_t) src - a16);
    const int        bytes = sh + IQ2_ROWS * (int) p.w_r;
    const int        n16   = (bytes + 15) / 16;
    for (int i = tid; i < n16; i += IQ2_WG) {
        ((sycl::uint4 *) wsl)[i] = ((const sycl::uint4 *) a16)[i];
    }
    sycl::group_barrier(it.get_group());

    const int        r    = tid / 8;
    const int        part = tid % 8;
    const uint8_t *  rw   = wsl + sh + r * (int) p.w_r;
    const float *    x    = (const float *) (p.x + t * p.x_t + e * p.x_e);
    const int        nsb  = (int) (p.K / 32);
    float            acc  = 0.0f;
    for (int sb = part; sb < nsb; sb += 8) {
        const uint8_t *  bp  = rw + (sb >> 3) * 98;
        const int        ib  = sb & 7;
        const uint16_t * b16 = (const uint16_t *) bp;
        const uint32_t   aux = (uint32_t) b16[33 + 2 * ib] | ((uint32_t) b16[34 + 2 * ib] << 16);
        const float      db  = (float) sycl::bit_cast<sycl::half>(b16[0]) * (0.5f + (float) (aux >> 28)) * 0.5f;
        float            s   = 0.0f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const sycl::float4 x0    = *(const sycl::float4 *) (x + sb * 32 + 8 * l);
            const sycl::float4 x1    = *(const sycl::float4 *) (x + sb * 32 + 8 * l + 4);
            const uint32_t     s7    = (aux >> (7 * l)) & 127u;
            const uint32_t     signs = s7 | ((sycl::popcount(s7) & 1u) << 7);
            const uint32_t     ij    = b16[1 + 4 * ib + l];
            const uint32_t     g1    = grid[ij & 0xFF];
            const uint32_t     g2    = grid[ij >> 8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s += iq_signed((g1 >> (8 * j)) & 0xFF, (signs >> j) & 1u) * x0[j];
                s += iq_signed((g2 >> (8 * j)) & 0xFF, (signs >> (4 + j)) & 1u) * x1[j];
            }
        }
        acc += db * s;
    }
    // sum the 8 lanes of the row (lanes 8k..8k+7 of a 16-lane sub-group)
    const sycl::sub_group sg = it.get_sub_group();
    acc += sycl::permute_group_by_xor(sg, acc, 4);
    acc += sycl::permute_group_by_xor(sg, acc, 2);
    acc += sycl::permute_group_by_xor(sg, acc, 1);
    if (part == 0) {
        y[row0 + r] = acc;
    }
}
}  // namespace

bool ggml_sycl_iq3xxs_mmvq_id_slm(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    static const int mode = getenv("GGML_SYCL_IQ3_MMVQ") ? atoi(getenv("GGML_SYCL_IQ3_MMVQ")) : 3;
    if (mode != 2 || src0->type != GGML_TYPE_IQ3_XXS || src0->ne[1] % IQ2_ROWS != 0 || src0->nb[1] * IQ2_ROWS > 16000) {
        return false;
    }
    if (src0->extra && ((const ggml_tensor_extra_gpu *) src0->extra)->optimized_feature.reorder) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || ids->ne[1] > 8 ||
        src0->ne[0] % 256 != 0 || src1->nb[0] != sizeof(float) || src1->ne[0] != src0->ne[0] ||
        (src1->ne[1] != 1 && src1->ne[1] != ids->ne[0]) || src1->ne[2] != ids->ne[1] || dst->ne[0] != src0->ne[1] ||
        (src1->nb[1] % 16) != 0 || (src1->nb[2] % 16) != 0 || ((uintptr_t) src1->data % 16) != 0) {
        return false;
    }
    iq3_params p{};
    p.w = (const char *) src0->data; p.x = (const char *) src1->data; p.ids = (const char *) ids->data;
    p.dst = (char *) dst->data;
    p.K = src0->ne[0]; p.N = src0->ne[1]; p.w_e = src0->nb[2]; p.w_r = src0->nb[1];
    p.x_e = src1->ne[1] == 1 ? 0 : src1->nb[1]; p.x_t = src1->nb[2];
    p.d_e = dst->nb[1]; p.d_t = dst->nb[2]; p.ids_e = ids->nb[0]; p.ids_t = ids->nb[1];
    p.n_slots = (int) ids->ne[0];
    const int64_t n_slots = ids->ne[0] * ids->ne[1];
    const int64_t n_wg    = p.N / IQ2_ROWS;
    const int     slm     = (int) (IQ2_ROWS * p.w_r + 32);
    ctx.stream()->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> grid(sycl::range<1>(256), cgh);
        sycl::local_accessor<sycl::uint4, 1> wsl(sycl::range<1>((slm + 15) / 16), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(n_slots, n_wg * IQ2_WG), sycl::range<2>(1, IQ2_WG)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                iq3_slm_kernel(p, it, grid.get_multi_ptr<sycl::access::decorated::no>().get(),
                               (uint8_t *) wsl.get_multi_ptr<sycl::access::decorated::no>().get());
            });
    });
    return true;
}

// [a770] IQ3_XXS expert mat-vec, v3: the activations are quantized to int8 per 32 values first (a plane of int8
// and one of f32 scales), so a lane reads 36 bytes of x per sub-block instead of 128 and the products are DP4A of
// the signed grid bytes. The 8 sign bits of 4 grid bytes become a byte mask (n * 0x00204081 spreads 4 bits to the
// byte lows), and a grid byte b is negated as (b ^ 0xFF) + 1 per byte (grid values are never 0, so no carry).
namespace {
struct xq_params {
    const char * x;
    int8_t *     q;
    float *      d;
    int64_t      K, x_r, x_t;  // byte strides of src1 rows (slot) and tokens
    int          rows_per_tok;
};

static void xq_kernel(const xq_params p, const sycl::nd_item<1> & it) {
    // one sub-group of 16 per 32-value group... one work-item per 32 values is enough here
    const int64_t g   = it.get_global_id(0);
    const int     ngr = (int) (p.K / 32);
    const int64_t row = (int) g / ngr;  // flattened (token, slot row); 32-bit division
    const int64_t c   = (int) g % ngr;
    const int64_t t   = (int) row / (int) p.rows_per_tok;
    const int64_t r   = (int) row % (int) p.rows_per_tok;
    const float * x   = (const float *) (p.x + t * p.x_t + r * p.x_r) + c * 32;
    float         v[32], amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const sycl::float4 f = *(const sycl::float4 *) (x + 4 * i);
        v[4 * i] = f[0]; v[4 * i + 1] = f[1]; v[4 * i + 2] = f[2]; v[4 * i + 3] = f[3];
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        amax = sycl::fmax(amax, sycl::fabs(v[i]));
    }
    const float d  = amax / 127.0f;
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    int8_t *    q  = p.q + row * p.K + c * 32;
#pragma unroll
    for (int i = 0; i < 32; i += 4) {
        const uint32_t w = (uint32_t) (uint8_t) (int8_t) sycl::round(v[i] * id) |
                           ((uint32_t) (uint8_t) (int8_t) sycl::round(v[i + 1] * id) << 8) |
                           ((uint32_t) (uint8_t) (int8_t) sycl::round(v[i + 2] * id) << 16) |
                           ((uint32_t) (uint8_t) (int8_t) sycl::round(v[i + 3] * id) << 24);
        *(uint32_t *) (q + i) = w;
    }
    p.d[row * ngr + c] = d;
}

static inline uint32_t iq_neg_mask(uint32_t n4) {  // 4 sign bits -> 0xFF in the bytes to negate
    return ((n4 * 0x00204081u) & 0x01010101u) * 0xFFu;
}

template <int R>
static void iq3_q8_kernel(const iq3_params p, const int8_t * xq, const float * xd, int xrows_per_tok,
                          const sycl::nd_item<2> & it, uint32_t * grid) {
    for (int i = it.get_local_id(1); i < 256; i += IQ_W * 16) {
        grid[i] = iq3xxs_grid[i];
    }
    sycl::group_barrier(it.get_group());
    const sycl::sub_group sg   = it.get_sub_group();
    const int             lane = it.get_local_id(1) % 16;
    const int             sgi  = it.get_local_id(1) / 16;
    const int             slot = it.get_group(0);
    const int             t    = slot / p.n_slots;
    const int             e    = slot % p.n_slots;
    const int             row0 = (it.get_group(1) * IQ_W + sgi) * R;
    if (row0 >= p.N) {
        return;
    }
    const int32_t ex = *(const int32_t *) (p.ids + t * p.ids_t + e * p.ids_e);
    float *       y  = (float *) (p.dst + t * p.d_t + e * p.d_e);
    if (ex < 0) {
        if (lane < R && row0 + lane < p.N) {
            y[row0 + lane] = 0.0f;
        }
        return;
    }
    const int        xr   = t * xrows_per_tok + (xrows_per_tok == 1 ? 0 : e);
    const int8_t *   xqr  = xq + (int64_t) xr * p.K;
    const float *    xdr  = xd + (int64_t) xr * (p.K / 32);
    const uint16_t * base = (const uint16_t *) (p.w + (int64_t) ex * p.w_e + (int64_t) row0 * p.w_r);
    const uint32_t   rs   = (uint32_t) (p.w_r / 2);

    float     acc[R] = {};
    const int nsb    = (int) (p.K / 32);
    for (int sb = lane; sb < nsb; sb += 16) {
        const uint32_t    bo = (uint32_t) (sb >> 3) * 49u;
        const uint32_t    ib = (uint32_t) (sb & 7);
        const sycl::uint4 qa = *(const sycl::uint4 *) (xqr + sb * 32);
        const sycl::uint4 qb = *(const sycl::uint4 *) (xqr + sb * 32 + 16);
        const uint32_t    xw[8] = { qa[0], qa[1], qa[2], qa[3], qb[0], qb[1], qb[2], qb[3] };
        const float       dx = xdr[sb];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t o   = r * rs + bo;
            const uint32_t aux = (uint32_t) base[o + 33 + 2 * ib] | ((uint32_t) base[o + 34 + 2 * ib] << 16);
            const float    db  = (float) sycl::bit_cast<sycl::half>(base[o]) * (0.5f + (float) (aux >> 28)) * 0.5f;
            int            si  = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t s7    = (aux >> (7 * l)) & 127u;
                const uint32_t signs = s7 | ((sycl::popcount(s7) & 1u) << 7);
                const uint32_t ij    = base[o + 1 + 4 * ib + l];
                const uint32_t g1    = grid[ij & 0xFF];
                const uint32_t g2    = grid[ij >> 8];
                const uint32_t m1    = iq_neg_mask(signs & 15u);
                const uint32_t m2    = iq_neg_mask(signs >> 4);
                const uint32_t v1    = (g1 ^ m1) + (m1 & 0x01010101u);
                const uint32_t v2    = (g2 ^ m2) + (m2 & 0x01010101u);
                si = ggml_sycl_dp4a((int) v1, (int) xw[2 * l], si);
                si = ggml_sycl_dp4a((int) v2, (int) xw[2 * l + 1], si);
            }
            acc[r] += db * dx * (float) si;
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
        if (lane == r && row0 + r < p.N) {
            y[row0 + r] = v;
        }
    }
}

// [a770] the same on the tiled layout (TL; a separate function: as a template flag of the plain kernel the plain
// instance came out slower, 53 vs 59 t/s)
template <int R, bool TL = false>
static void iq3_q8_kernel_tl(const iq3_params p, const int8_t * xq, const float * xd, int xrows_per_tok,
                          const sycl::nd_item<2> & it, uint32_t * grid) {
    for (int i = it.get_local_id(1); i < 256; i += IQ_W * 16) {
        grid[i] = iq3xxs_grid[i];
    }
    sycl::group_barrier(it.get_group());
    const sycl::sub_group sg   = it.get_sub_group();
    const int             lane = it.get_local_id(1) % 16;
    const int             sgi  = it.get_local_id(1) / 16;
    const int             slot = it.get_group(0);
    const int             t    = slot / p.n_slots;
    const int             e    = slot % p.n_slots;
    const int             row0 = (it.get_group(1) * IQ_W + sgi) * R;
    if (row0 >= p.N) {
        return;
    }
    const int32_t ex = *(const int32_t *) (p.ids + t * p.ids_t + e * p.ids_e);
    float *       y  = (float *) (p.dst + t * p.d_t + e * p.d_e);
    if (ex < 0) {
        if (lane < R && row0 + lane < p.N) {
            y[row0 + lane] = 0.0f;
        }
        return;
    }
    const int        xr   = t * xrows_per_tok + (xrows_per_tok == 1 ? 0 : e);
    const int8_t *   xqr  = xq + (int64_t) xr * p.K;
    const float *    xdr  = xd + (int64_t) xr * (p.K / 32);
    // [a770] TL: the 16-row tiled layout of the grouped GEMM (ggml-sycl.cpp reorder_qw_iq3_tile16): per (16 rows,
    // superblock) d [16], qs [8 steps][16 rows][4 u16], aux [8][16][2 u16], in u16
    const uint16_t * base = (const uint16_t *) (p.w + (int64_t) ex * p.w_e + (TL ? 0 : (int64_t) row0 * p.w_r));
    const uint32_t   nib  = (uint32_t) (p.K / 256);
    const uint32_t   rs   = (uint32_t) (p.w_r / 2);

    float     acc[R] = {};
    const int nsb    = (int) (p.K / 32);
    for (int sb = lane; sb < nsb; sb += 16) {
        const uint32_t    bo = (uint32_t) (sb >> 3) * 49u;
        const uint32_t    ib = (uint32_t) (sb & 7);
        const sycl::uint4 qa = *(const sycl::uint4 *) (xqr + sb * 32);
        const sycl::uint4 qb = *(const sycl::uint4 *) (xqr + sb * 32 + 16);
        const uint32_t    xw[8] = { qa[0], qa[1], qa[2], qa[3], qb[0], qb[1], qb[2], qb[3] };
        const float       dx = xdr[sb];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t o   = r * rs + bo;
            const uint32_t tb  = TL ? (((uint32_t) (row0 + r) >> 4) * nib + (uint32_t) (sb >> 3)) * 784u : 0u;
            const uint32_t trr = TL ? (uint32_t) (row0 + r) & 15u : 0u;
            const uint32_t i_d = TL ? tb + trr : o;
            const uint32_t i_a = TL ? tb + 528u + ib * 32u + trr * 2u : o + 33 + 2 * ib;
            const uint32_t i_q = TL ? tb + 16u + ib * 64u + trr * 4u : o + 1 + 4 * ib;
            const uint32_t aux = (uint32_t) base[i_a] | ((uint32_t) base[i_a + 1] << 16);
            const float    db  = (float) sycl::bit_cast<sycl::half>(base[i_d]) * (0.5f + (float) (aux >> 28)) * 0.5f;
            int            si  = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t s7    = (aux >> (7 * l)) & 127u;
                const uint32_t signs = s7 | ((sycl::popcount(s7) & 1u) << 7);
                const uint32_t ij    = base[i_q + l];
                const uint32_t g1    = grid[ij & 0xFF];
                const uint32_t g2    = grid[ij >> 8];
                const uint32_t m1    = iq_neg_mask(signs & 15u);
                const uint32_t m2    = iq_neg_mask(signs >> 4);
                const uint32_t v1    = (g1 ^ m1) + (m1 & 0x01010101u);
                const uint32_t v2    = (g2 ^ m2) + (m2 & 0x01010101u);
                si = ggml_sycl_dp4a((int) v1, (int) xw[2 * l], si);
                si = ggml_sycl_dp4a((int) v2, (int) xw[2 * l + 1], si);
            }
            acc[r] += db * dx * (float) si;
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
        if (lane == r && row0 + r < p.N) {
            y[row0 + r] = v;
        }
    }
}

// [a770] multi-token form (speculative verification, small batches): the work-groups of slot (t, e) whose expert
// already appeared at an earlier slot return; the first slot of an expert collects every token that selected it
// and computes their rows from one read of the weights. NT is the most tokens of one expert (the batch size).
template <int R, int NT>
static void iq3_q8_multi_kernel(const iq3_params p, const int8_t * xq, const float * xd, int xrows_per_tok, int n_tok,
                                const sycl::nd_item<2> & it, uint32_t * grid) {
    const int slot = it.get_group(0);
    const int t    = slot / p.n_slots;
    const int e    = slot % p.n_slots;
    const int32_t ex = *(const int32_t *) (p.ids + t * p.ids_t + e * p.ids_e);
    // first occurrence? (slots in token-major order)
    for (int s2 = 0; s2 < slot; ++s2) {
        const int t2 = s2 / p.n_slots, e2 = s2 % p.n_slots;
        if (*(const int32_t *) (p.ids + t2 * p.ids_t + e2 * p.ids_e) == ex) {
            return;  // whole work-group returns together: ex and slot are uniform
        }
    }
    for (int i = it.get_local_id(1); i < 256; i += IQ_W * 16) {
        grid[i] = iq3xxs_grid[i];
    }
    sycl::group_barrier(it.get_group());
    const sycl::sub_group sg   = it.get_sub_group();
    const int             lane = it.get_local_id(1) % 16;
    const int             sgi  = it.get_local_id(1) / 16;
    const int             row0 = (it.get_group(1) * IQ_W + sgi) * R;
    if (row0 >= p.N) {
        return;
    }
    // the tokens (and their slot) that selected ex, from this one on
    int tk_t[NT], tk_e[NT], ntk = 0;
#pragma unroll
    for (int k = 0; k < NT; ++k) { tk_t[k] = 0; tk_e[k] = 0; }
    for (int s2 = slot; s2 < n_tok * p.n_slots && ntk < NT; ++s2) {
        const int t2 = s2 / p.n_slots, e2 = s2 % p.n_slots;
        if (*(const int32_t *) (p.ids + t2 * p.ids_t + e2 * p.ids_e) == ex) {
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (k == ntk) { tk_t[k] = t2; tk_e[k] = e2; }
            }
            ntk++;
        }
    }
    if (ex < 0) {
        for (int k = 0; k < ntk; ++k) {
            float * y = (float *) (p.dst + tk_t[k] * p.d_t + tk_e[k] * p.d_e);
            if (lane < R) y[row0 + lane] = 0.0f;
        }
        return;
    }
    const uint16_t * base = (const uint16_t *) (p.w + (int64_t) ex * p.w_e + (int64_t) row0 * p.w_r);
    const uint32_t   rs   = (uint32_t) (p.w_r / 2);
    float            acc[R][NT] = {};
    const int        nsb  = (int) (p.K / 32);
    for (int sb = lane; sb < nsb; sb += 16) {
        const uint32_t bo = (uint32_t) (sb >> 3) * 49u;
        const uint32_t ib = (uint32_t) (sb & 7);
        uint32_t       xw[NT][8];
        float          dx[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            const int      xr  = tk_t[k] * xrows_per_tok + (xrows_per_tok == 1 ? 0 : tk_e[k]);
            const int8_t * xqr = xq + (int64_t) xr * p.K;
            const sycl::uint4 qa = *(const sycl::uint4 *) (xqr + sb * 32);
            const sycl::uint4 qb = *(const sycl::uint4 *) (xqr + sb * 32 + 16);
            xw[k][0] = qa[0]; xw[k][1] = qa[1]; xw[k][2] = qa[2]; xw[k][3] = qa[3];
            xw[k][4] = qb[0]; xw[k][5] = qb[1]; xw[k][6] = qb[2]; xw[k][7] = qb[3];
            dx[k] = k < ntk ? xd[(int64_t) xr * (p.K / 32) + sb] : 0.0f;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t o   = r * rs + bo;
            const uint32_t aux = (uint32_t) base[o + 33 + 2 * ib] | ((uint32_t) base[o + 34 + 2 * ib] << 16);
            const float    db  = (float) sycl::bit_cast<sycl::half>(base[o]) * (0.5f + (float) (aux >> 28)) * 0.5f;
            int            si[NT] = {};
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t s7    = (aux >> (7 * l)) & 127u;
                const uint32_t signs = s7 | ((sycl::popcount(s7) & 1u) << 7);
                const uint32_t ij    = base[o + 1 + 4 * ib + l];
                const uint32_t m1    = iq_neg_mask(signs & 15u), m2 = iq_neg_mask(signs >> 4);
                const uint32_t g1    = grid[ij & 0xFF], g2 = grid[ij >> 8];
                const uint32_t v1    = (g1 ^ m1) + (m1 & 0x01010101u);
                const uint32_t v2    = (g2 ^ m2) + (m2 & 0x01010101u);
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    si[k] = ggml_sycl_dp4a((int) v1, (int) xw[k][2 * l], si[k]);
                    si[k] = ggml_sycl_dp4a((int) v2, (int) xw[k][2 * l + 1], si[k]);
                }
            }
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                acc[r][k] += db * dx[k] * (float) si[k];
            }
        }
    }
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        if (k < ntk) {
            float * y = (float *) (p.dst + tk_t[k] * p.d_t + tk_e[k] * p.d_e);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float v = sycl::reduce_over_group(sg, acc[r][k], sycl::plus<float>());
                if (lane == r && row0 + r < p.N) {
                    y[row0 + r] = v;
                }
            }
        }
    }
}

template <int R, int NT, bool TL = false>
static void iq3_q8_multi_kernel_tl(const iq3_params p, const int8_t * xq, const float * xd, int xrows_per_tok, int n_tok,
                                const sycl::nd_item<2> & it, uint32_t * grid) {
    const int slot = it.get_group(0);
    const int t    = slot / p.n_slots;
    const int e    = slot % p.n_slots;
    const int32_t ex = *(const int32_t *) (p.ids + t * p.ids_t + e * p.ids_e);
    // first occurrence? (slots in token-major order)
    for (int s2 = 0; s2 < slot; ++s2) {
        const int t2 = s2 / p.n_slots, e2 = s2 % p.n_slots;
        if (*(const int32_t *) (p.ids + t2 * p.ids_t + e2 * p.ids_e) == ex) {
            return;  // whole work-group returns together: ex and slot are uniform
        }
    }
    for (int i = it.get_local_id(1); i < 256; i += IQ_W * 16) {
        grid[i] = iq3xxs_grid[i];
    }
    sycl::group_barrier(it.get_group());
    const sycl::sub_group sg   = it.get_sub_group();
    const int             lane = it.get_local_id(1) % 16;
    const int             sgi  = it.get_local_id(1) / 16;
    const int             row0 = (it.get_group(1) * IQ_W + sgi) * R;
    if (row0 >= p.N) {
        return;
    }
    // the tokens (and their slot) that selected ex, from this one on
    int tk_t[NT], tk_e[NT], ntk = 0;
#pragma unroll
    for (int k = 0; k < NT; ++k) { tk_t[k] = 0; tk_e[k] = 0; }
    for (int s2 = slot; s2 < n_tok * p.n_slots && ntk < NT; ++s2) {
        const int t2 = s2 / p.n_slots, e2 = s2 % p.n_slots;
        if (*(const int32_t *) (p.ids + t2 * p.ids_t + e2 * p.ids_e) == ex) {
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (k == ntk) { tk_t[k] = t2; tk_e[k] = e2; }
            }
            ntk++;
        }
    }
    if (ex < 0) {
        for (int k = 0; k < ntk; ++k) {
            float * y = (float *) (p.dst + tk_t[k] * p.d_t + tk_e[k] * p.d_e);
            if (lane < R) y[row0 + lane] = 0.0f;
        }
        return;
    }
    // [a770] TL: the 16-row tiled layout of the grouped GEMM (ggml-sycl.cpp reorder_qw_iq3_tile16): per (16 rows,
    // superblock) d [16], qs [8 steps][16 rows][4 u16], aux [8][16][2 u16], in u16
    const uint16_t * base = (const uint16_t *) (p.w + (int64_t) ex * p.w_e + (TL ? 0 : (int64_t) row0 * p.w_r));
    const uint32_t   nib  = (uint32_t) (p.K / 256);
    const uint32_t   rs   = (uint32_t) (p.w_r / 2);
    float            acc[R][NT] = {};
    const int        nsb  = (int) (p.K / 32);
    for (int sb = lane; sb < nsb; sb += 16) {
        const uint32_t bo = (uint32_t) (sb >> 3) * 49u;
        const uint32_t ib = (uint32_t) (sb & 7);
        uint32_t       xw[NT][8];
        float          dx[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            const int      xr  = tk_t[k] * xrows_per_tok + (xrows_per_tok == 1 ? 0 : tk_e[k]);
            const int8_t * xqr = xq + (int64_t) xr * p.K;
            const sycl::uint4 qa = *(const sycl::uint4 *) (xqr + sb * 32);
            const sycl::uint4 qb = *(const sycl::uint4 *) (xqr + sb * 32 + 16);
            xw[k][0] = qa[0]; xw[k][1] = qa[1]; xw[k][2] = qa[2]; xw[k][3] = qa[3];
            xw[k][4] = qb[0]; xw[k][5] = qb[1]; xw[k][6] = qb[2]; xw[k][7] = qb[3];
            dx[k] = k < ntk ? xd[(int64_t) xr * (p.K / 32) + sb] : 0.0f;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t o   = r * rs + bo;
            const uint32_t tb  = TL ? (((uint32_t) (row0 + r) >> 4) * nib + (uint32_t) (sb >> 3)) * 784u : 0u;
            const uint32_t trr = TL ? (uint32_t) (row0 + r) & 15u : 0u;
            const uint32_t i_d = TL ? tb + trr : o;
            const uint32_t i_a = TL ? tb + 528u + ib * 32u + trr * 2u : o + 33 + 2 * ib;
            const uint32_t i_q = TL ? tb + 16u + ib * 64u + trr * 4u : o + 1 + 4 * ib;
            const uint32_t aux = (uint32_t) base[i_a] | ((uint32_t) base[i_a + 1] << 16);
            const float    db  = (float) sycl::bit_cast<sycl::half>(base[i_d]) * (0.5f + (float) (aux >> 28)) * 0.5f;
            int            si[NT] = {};
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t s7    = (aux >> (7 * l)) & 127u;
                const uint32_t signs = s7 | ((sycl::popcount(s7) & 1u) << 7);
                const uint32_t ij    = base[i_q + l];
                const uint32_t m1    = iq_neg_mask(signs & 15u), m2 = iq_neg_mask(signs >> 4);
                const uint32_t g1    = grid[ij & 0xFF], g2 = grid[ij >> 8];
                const uint32_t v1    = (g1 ^ m1) + (m1 & 0x01010101u);
                const uint32_t v2    = (g2 ^ m2) + (m2 & 0x01010101u);
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    si[k] = ggml_sycl_dp4a((int) v1, (int) xw[k][2 * l], si[k]);
                    si[k] = ggml_sycl_dp4a((int) v2, (int) xw[k][2 * l + 1], si[k]);
                }
            }
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                acc[r][k] += db * dx[k] * (float) si[k];
            }
        }
    }
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        if (k < ntk) {
            float * y = (float *) (p.dst + tk_t[k] * p.d_t + tk_e[k] * p.d_e);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float v = sycl::reduce_over_group(sg, acc[r][k], sycl::plus<float>());
                if (lane == r && row0 + r < p.N) {
                    y[row0 + r] = v;
                }
            }
        }
    }
}
}  // namespace

namespace {
// [a770] IQ3_XXS expert mat-vec on the 16-row tiled layout (ggml-sycl.cpp reorder_qw_iq3_tile16), for NT tokens. A
// sub-group takes 8 rows, two lanes a row (even / odd sub-blocks of each superblock): the 8 rows' qs of a k step are
// 64 consecutive bytes, so the sub-group's loads are one cache line (the per-sub-block lanes of iq3_q8_kernel hit 16
// lines on this layout: decode 58.8 -> 44.7 t/s). NT > 1: the first slot of an expert takes every token that chose it.
template <int NT>
static void iq3_tl_kernel(const iq3_params p, const int8_t * xq, const float * xd, int xrows_per_tok, int n_tok,
                          const sycl::nd_item<2> & it, uint32_t * grid) {
    const int     slot = it.get_group(0);
    const int     t    = slot / p.n_slots;
    const int     e    = slot % p.n_slots;
    const int32_t ex   = *(const int32_t *) (p.ids + t * p.ids_t + e * p.ids_e);
    if (NT > 1) {
        for (int s2 = 0; s2 < slot; ++s2) {
            const int t2 = s2 / p.n_slots, e2 = s2 % p.n_slots;
            if (*(const int32_t *) (p.ids + t2 * p.ids_t + e2 * p.ids_e) == ex) {
                return;
            }
        }
    }
    for (int i = it.get_local_id(1); i < 256; i += IQ_W * 16) {
        grid[i] = iq3xxs_grid[i];
    }
    sycl::group_barrier(it.get_group());
    const sycl::sub_group sg   = it.get_sub_group();
    const int             lane = it.get_local_id(1) % 16;
    const int             sgi  = it.get_local_id(1) / 16;
    const int             row0 = (it.get_group(1) * IQ_W + sgi) * 8;
    if (row0 >= p.N) {
        return;
    }
    const int r8 = lane >> 1, kh = lane & 1;
    const int row = row0 + r8;
    int tk_t[NT], tk_e[NT], ntk = 0;
#pragma unroll
    for (int k = 0; k < NT; ++k) { tk_t[k] = t; tk_e[k] = e; }
    if (NT == 1) {
        ntk = 1;
    } else {
        for (int s2 = slot; s2 < n_tok * p.n_slots && ntk < NT; ++s2) {
            const int t2 = s2 / p.n_slots, e2 = s2 % p.n_slots;
            if (*(const int32_t *) (p.ids + t2 * p.ids_t + e2 * p.ids_e) == ex) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    if (k == ntk) { tk_t[k] = t2; tk_e[k] = e2; }
                }
                ntk++;
            }
        }
    }
    if (ex < 0) {
        for (int k = 0; k < ntk; ++k) {
            float * y = (float *) (p.dst + tk_t[k] * p.d_t + tk_e[k] * p.d_e);
            if (kh == 0) y[row] = 0.0f;
        }
        return;
    }
    const int8_t * xqr[NT];
    const float *  xdr[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        const int xr = tk_t[k] * xrows_per_tok + (xrows_per_tok == 1 ? 0 : tk_e[k]);
        xqr[k] = xq + (int64_t) xr * p.K;
        xdr[k] = xd + (int64_t) xr * (p.K / 32);
    }
    const uint8_t * wb  = (const uint8_t *) (p.w + (int64_t) ex * p.w_e);
    const int       nib = (int) (p.K / 256);
    const int       rr  = row & 15;
    float           acc[NT] = {};
    for (int ib8 = 0; ib8 < nib; ++ib8) {
        const uint8_t * blk = wb + ((int64_t) (row >> 4) * nib + ib8) * 1568;
        const float     d   = (float) sycl::bit_cast<sycl::half>(*(const uint16_t *) (blk + rr * 2));
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const int          j   = jj * 2 + kh;
            const int          sb  = ib8 * 8 + j;
            const uint32_t     aux = *(const uint32_t *) (blk + 1056 + j * 64 + rr * 4);
            const sycl::uint2  qs  = *(const sycl::uint2 *) (blk + 32 + j * 128 + rr * 8);
            const float        db  = d * (0.5f + (float) (aux >> 28)) * 0.5f;
            uint32_t           v[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t s7    = (aux >> (7 * l)) & 127u;
                const uint32_t signs = s7 | ((sycl::popcount(s7) & 1u) << 7);
                const uint32_t ij    = (l < 2 ? qs[0] : qs[1]) >> (16 * (l & 1));
                const uint32_t g1    = grid[ij & 0xFF];
                const uint32_t g2    = grid[(ij >> 8) & 0xFF];
                const uint32_t m1    = iq_neg_mask(signs & 15u);
                const uint32_t m2    = iq_neg_mask(signs >> 4);
                v[2 * l]     = (g1 ^ m1) + (m1 & 0x01010101u);
                v[2 * l + 1] = (g2 ^ m2) + (m2 & 0x01010101u);
            }
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (k < ntk) {
                    const sycl::uint4 qa = *(const sycl::uint4 *) (xqr[k] + sb * 32);
                    const sycl::uint4 qb = *(const sycl::uint4 *) (xqr[k] + sb * 32 + 16);
                    int si = 0;
                    si = ggml_sycl_dp4a((int) v[0], (int) qa[0], si);
                    si = ggml_sycl_dp4a((int) v[1], (int) qa[1], si);
                    si = ggml_sycl_dp4a((int) v[2], (int) qa[2], si);
                    si = ggml_sycl_dp4a((int) v[3], (int) qa[3], si);
                    si = ggml_sycl_dp4a((int) v[4], (int) qb[0], si);
                    si = ggml_sycl_dp4a((int) v[5], (int) qb[1], si);
                    si = ggml_sycl_dp4a((int) v[6], (int) qb[2], si);
                    si = ggml_sycl_dp4a((int) v[7], (int) qb[3], si);
                    acc[k] += db * xdr[k][sb] * (float) si;
                }
            }
        }
    }
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        const float v = acc[k] + sycl::permute_group_by_xor(sg, acc[k], 1);
        if (k < ntk && kh == 0) {
            float * y = (float *) (p.dst + tk_t[k] * p.d_t + tk_e[k] * p.d_e);
            y[row] = v;
        }
    }
}
}  // namespace

bool ggml_sycl_iq3xxs_mmvq_id_q8(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    static const int mode = getenv("GGML_SYCL_IQ3_MMVQ") ? atoi(getenv("GGML_SYCL_IQ3_MMVQ")) : 3;
    if (mode != 3 || src0->type != GGML_TYPE_IQ3_XXS) {
        return false;
    }
    // [a770] reordered = the 16-row tiled layout (ggml-sycl.cpp reorder_qw_iq3_tile16)
    const bool tl = src0->extra && ((const ggml_tensor_extra_gpu *) src0->extra)->optimized_feature.reorder;
    static const int RR = getenv("GGML_SYCL_IQ3_R") ? atoi(getenv("GGML_SYCL_IQ3_R")) : 8;
    const int R = RR;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || ids->ne[1] > 8 ||
        src0->ne[0] % 256 != 0 || src0->ne[1] % R != 0 || src1->nb[0] != sizeof(float) || src1->ne[0] != src0->ne[0] ||
        (src1->ne[1] != 1 && src1->ne[1] != ids->ne[0]) || src1->ne[2] != ids->ne[1] || dst->ne[0] != src0->ne[1] ||
        (src1->nb[1] % 16) != 0 || (src1->nb[2] % 16) != 0 || ((uintptr_t) src1->data % 16) != 0) {
        return false;
    }
    iq3_params p{};
    p.w = (const char *) src0->data; p.x = (const char *) src1->data; p.ids = (const char *) ids->data;
    p.dst = (char *) dst->data;
    p.K = src0->ne[0]; p.N = src0->ne[1]; p.w_e = src0->nb[2]; p.w_r = src0->nb[1];
    p.x_e = src1->ne[1] == 1 ? 0 : src1->nb[1]; p.x_t = src1->nb[2];
    p.d_e = dst->nb[1]; p.d_t = dst->nb[2]; p.ids_e = ids->nb[0]; p.ids_t = ids->nb[1];
    p.n_slots = (int) ids->ne[0];
    const int     xrows_per_tok = (int) src1->ne[1];
    const int64_t n_xrows       = xrows_per_tok * src1->ne[2];
    ggml_sycl_pool_alloc<int8_t> q(ctx.pool(), (size_t) n_xrows * p.K);
    ggml_sycl_pool_alloc<float>  d(ctx.pool(), (size_t) n_xrows * (p.K / 32));
    xq_params xp{ (const char *) src1->data, q.get(), d.get(), p.K, src1->nb[1], src1->nb[2], xrows_per_tok };
    const int64_t ngroups = n_xrows * (p.K / 32);
    ctx.stream()->parallel_for(sycl::nd_range<1>(sycl::range<1>((ngroups + 63) / 64 * 64), sycl::range<1>(64)),
                               [=](sycl::nd_item<1> it) {
                                   if ((int64_t) it.get_global_id(0) < ngroups) {
                                       xq_kernel(xp, it);
                                   }
                               });
    const int8_t * qp = q.get();
    const float *  dp = d.get();
    const int64_t n_slots = ids->ne[0] * ids->ne[1];
    const int     n_tok   = (int) ids->ne[1];
    // the row-lane kernel measured slower than iq3_q8_kernel<R, true> (57.8 vs 59.0 t/s): GGML_SYCL_IQ3_TLK=1 only
    static const bool tl_rows = getenv("GGML_SYCL_IQ3_TLK") && atoi(getenv("GGML_SYCL_IQ3_TLK"));
    if (tl && tl_rows && src0->ne[1] % 8 == 0) {
        const int64_t n_wgt = (p.N + IQ_W * 8 - 1) / (IQ_W * 8);
        auto launch_tl = [&](auto nt_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            ctx.stream()->submit([&](sycl::handler & cgh) {
                sycl::local_accessor<uint32_t, 1> grid(sycl::range<1>(256), cgh);
                cgh.parallel_for(
                    sycl::nd_range<2>(sycl::range<2>(n_slots, n_wgt * IQ_W * 16), sycl::range<2>(1, IQ_W * 16)),
                    [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                        iq3_tl_kernel<NT>(p, qp, dp, xrows_per_tok, n_tok, it,
                                          grid.get_multi_ptr<sycl::access::decorated::no>().get());
                    });
            });
        };
        if (n_tok == 1) {
            launch_tl(std::integral_constant<int, 1>{});
        } else if (n_tok == 2) {
            launch_tl(std::integral_constant<int, 2>{});
        } else if (n_tok <= 4) {
            launch_tl(std::integral_constant<int, 4>{});
        } else {
            launch_tl(std::integral_constant<int, 8>{});
        }
        return true;
    }
    if (n_tok > 1 && n_tok <= 4) {  // one read of an expert's weights for all the tokens that selected it
        auto launch = [&](auto nt_tag, auto r_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            constexpr int RR2 = decltype(r_tag)::value;
            const int64_t n_wgm = (p.N + IQ_W * RR2 - 1) / (IQ_W * RR2);
            auto go = [&](auto tl_tag) {
                constexpr bool TLv = decltype(tl_tag)::value;
                ctx.stream()->submit([&](sycl::handler & cgh) {
                    sycl::local_accessor<uint32_t, 1> grid(sycl::range<1>(256), cgh);
                    cgh.parallel_for(
                        sycl::nd_range<2>(sycl::range<2>(n_slots, n_wgm * IQ_W * 16), sycl::range<2>(1, IQ_W * 16)),
                        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                            if constexpr (TLv) {
                                iq3_q8_multi_kernel_tl<RR2, NT, true>(p, qp, dp, xrows_per_tok, n_tok, it,
                                                                      grid.get_multi_ptr<sycl::access::decorated::no>().get());
                            } else {
                                iq3_q8_multi_kernel<RR2, NT>(p, qp, dp, xrows_per_tok, n_tok, it,
                                                            grid.get_multi_ptr<sycl::access::decorated::no>().get());
                            }
                        });
                });
            };
            if (tl) {
                go(std::true_type{});
            } else {
                go(std::false_type{});
            }
        };
        if (n_tok == 2) {
            launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
        } else {
            launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
        }
        return true;
    }
    const int64_t n_wg    = (p.N + IQ_W * R - 1) / (IQ_W * R);
    auto go1 = [&](auto r_tag, auto tl_tag) {
        constexpr int  RV  = decltype(r_tag)::value;
        constexpr bool TLv = decltype(tl_tag)::value;
        ctx.stream()->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<uint32_t, 1> grid(sycl::range<1>(256), cgh);
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(n_slots, n_wg * IQ_W * 16), sycl::range<2>(1, IQ_W * 16)),
                [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                    if constexpr (TLv) {
                        iq3_q8_kernel_tl<RV, true>(p, qp, dp, xrows_per_tok, it,
                                                   grid.get_multi_ptr<sycl::access::decorated::no>().get());
                    } else {
                        iq3_q8_kernel<RV>(p, qp, dp, xrows_per_tok, it, grid.get_multi_ptr<sycl::access::decorated::no>().get());
                    }
                });
        });
    };
    auto go_r = [&](auto tl_tag) {
        if (R == 16) {
            go1(std::integral_constant<int, 16>{}, tl_tag);
        } else if (R == 8) {
            go1(std::integral_constant<int, 8>{}, tl_tag);
        } else if (R == 2) {
            go1(std::integral_constant<int, 2>{}, tl_tag);
        } else {
            go1(std::integral_constant<int, 4>{}, tl_tag);
        }
    };
    if (tl) {
        go_r(std::true_type{});
    } else {
        go_r(std::false_type{});
    }
    return true;
}

// [a770] IQ4_NL expert mat-vec of one token: a block is d (half) and 16 bytes, byte j holding value j in its low
// nibble and value 16 + j in its high one (kvalues_iq4nl). A sub-group of 16 lanes computes R rows of one expert;
// its work unit is a quarter block (bytes 4q..4q+3: 8 values), lane l taking the units l, l + 16, ... so 4 lanes
// share a block and K = 1152 is 9 whole passes. x is read as f32, so there is no quantization kernel before it.
// The 16 code values come from an SLM table with a copy per lane (entry c of lane l at 16 c + l): the 16 lanes
// always read 16 different banks (sub-group shuffles instead: 121 us a call). The generic MoE mat-vec (one row a
// sub-group, after a q8_1 quantization) took 127 us a call in decode, this one 82 (R = 4: 105, R = 16: 107).
namespace {
template <int R>
static void iq4nl_kernel(const iq3_params p, const sycl::nd_item<2> & it, float * tab) {
    // the 16 code values once per lane: entry c of lane l at 16 c + l, so the 16 lanes read 16 different banks
    for (int i = it.get_local_id(1); i < 256; i += IQ_W * 16) {
        tab[i] = (float) kvalues_iq4nl[i >> 4];
    }
    sycl::group_barrier(it.get_group());
    const sycl::sub_group sg   = it.get_sub_group();
    const int             lane = it.get_local_id(1) % 16;
    const int             sgi  = it.get_local_id(1) / 16;
    const int             slot = it.get_group(0);
    const int             t    = slot / p.n_slots;
    const int             e    = slot % p.n_slots;
    const int             row0 = (it.get_group(1) * IQ_W + sgi) * R;
    if (row0 >= p.N) {
        return;
    }
    const int32_t ex = *(const int32_t *) (p.ids + t * p.ids_t + e * p.ids_e);
    float *       y  = (float *) (p.dst + t * p.d_t + e * p.d_e);
    if (ex < 0) {
        if (lane < R && row0 + lane < p.N) {
            y[row0 + lane] = 0.0f;
        }
        return;
    }
    const float *   tl    = tab + lane;
    const float *   x     = (const float *) (p.x + t * p.x_t + e * p.x_e);
    const uint8_t * base  = (const uint8_t *) p.w + (int64_t) ex * p.w_e + (int64_t) row0 * p.w_r;
    const int       nu    = (int) (p.K / 8);  // quarter blocks
    const int       npass = (nu + 15) / 16;
    float           acc[R] = {};
    for (int ps = 0; ps < npass; ++ps) {
        const int  u0 = lane + 16 * ps;
        const bool on = u0 < nu;
        const int  u  = on ? u0 : 0;
        const int  b  = u >> 2;
        const int  q  = u & 3;
        const sycl::float4 xl = *(const sycl::float4 *) (x + b * 32 + 4 * q);
        const sycl::float4 xh = *(const sycl::float4 *) (x + b * 32 + 16 + 4 * q);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint16_t * blk = (const uint16_t *) (base + (int64_t) r * p.w_r + b * 18);
            const float      d   = on ? (float) sycl::bit_cast<sycl::half>(blk[0]) : 0.0f;
            const uint32_t   qq  = (uint32_t) blk[1 + 2 * q] | ((uint32_t) blk[2 + 2 * q] << 16);
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float lo = tl[((qq >> (8 * j)) & 15u) * 16];
                const float hi = tl[((qq >> (8 * j + 4)) & 15u) * 16];
                s = sycl::fma(lo, xl[j], s);
                s = sycl::fma(hi, xh[j], s);
            }
            acc[r] = sycl::fma(d, s, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
        if (lane == r && row0 + r < p.N) {
            y[row0 + r] = v;
        }
    }
}
}  // namespace

bool ggml_sycl_iq4nl_mmvq_id(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    static const int R = getenv("GGML_SYCL_IQ4NL_R") ? atoi(getenv("GGML_SYCL_IQ4NL_R")) : 8;
    if (R <= 0 || src0->type != GGML_TYPE_IQ4_NL || (src0->extra && ((const ggml_tensor_extra_gpu *) src0->extra)->optimized_feature.reorder) ||
        src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || ids->ne[1] != 1 ||
        src0->ne[0] % 32 != 0 || src0->ne[1] % R != 0 || src0->nb[1] % 2 != 0 || src1->nb[0] != sizeof(float) ||
        src1->ne[0] != src0->ne[0] || (src1->ne[1] != 1 && src1->ne[1] != ids->ne[0]) || src1->ne[2] != 1 ||
        dst->ne[0] != src0->ne[1] || (src1->nb[1] % 16) != 0 || ((uintptr_t) src1->data % 16) != 0) {
        return false;
    }
    iq3_params p{};
    p.w = (const char *) src0->data; p.x = (const char *) src1->data; p.ids = (const char *) ids->data;
    p.dst = (char *) dst->data;
    p.K = src0->ne[0]; p.N = src0->ne[1]; p.w_e = src0->nb[2]; p.w_r = src0->nb[1];
    p.x_e = src1->ne[1] == 1 ? 0 : src1->nb[1]; p.x_t = src1->nb[2];
    p.d_e = dst->nb[1]; p.d_t = dst->nb[2]; p.ids_e = ids->nb[0]; p.ids_t = ids->nb[1];
    p.n_slots = (int) ids->ne[0];
    const int64_t n_slots = ids->ne[0];
    auto go = [&](auto r_tag) {
        constexpr int RV  = decltype(r_tag)::value;
        const int64_t nwg = (p.N + IQ_W * RV - 1) / (IQ_W * RV);
        ctx.stream()->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> tab(sycl::range<1>(256), cgh);
            cgh.parallel_for(sycl::nd_range<2>(sycl::range<2>(n_slots, nwg * IQ_W * 16), sycl::range<2>(1, IQ_W * 16)),
                             [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                                 iq4nl_kernel<RV>(p, it, tab.get_multi_ptr<sycl::access::decorated::no>().get());
                             });
        });
    };
    if (R == 4) {
        go(std::integral_constant<int, 4>{});
    } else if (R == 16) {
        go(std::integral_constant<int, 16>{});
    } else {
        go(std::integral_constant<int, 8>{});
    }
    return true;
}
