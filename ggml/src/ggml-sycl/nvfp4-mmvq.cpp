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
};

static void nv_kernel(const nv_params p, const sycl::nd_item<2> & it) {
    const sycl::sub_group sg   = it.get_sub_group();
    const int             lane = it.get_local_id(1) % NV_SG;
    const int             sgi  = it.get_local_id(1) / NV_SG;
    const int64_t         slot = it.get_group(0);
    const int64_t         t    = slot / p.n_slots;
    const int64_t         e    = slot % p.n_slots;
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
    const int nsb = (int) (p.K / 16);
    for (int sb = lane; sb < nsb; sb += NV_SG) {
        const int64_t blk = sb >> 2;
        const int     sub = sb & 3;
        const sycl::float4 x0 = *(const sycl::float4 *) (x + sb * 16 + 0);
        const sycl::float4 x1 = *(const sycl::float4 *) (x + sb * 16 + 4);
        const sycl::float4 x2 = *(const sycl::float4 *) (x + sb * 16 + 8);
        const sycl::float4 x3 = *(const sycl::float4 *) (x + sb * 16 + 12);
#pragma unroll
        for (int r = 0; r < NV_R; ++r) {
            const char *   bp = wb + r * p.w_r + blk * 36;
            const float    d  = nv_scale((uint8_t) bp[sub]);
            const uint32_t q0 = *(const uint32_t *) (bp + 4 + sub * 8);      // bytes 0..3
            const uint32_t q1 = *(const uint32_t *) (bp + 4 + sub * 8 + 4);  // bytes 4..7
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
            float s = a0[0] * x0[0] + a0[1] * x0[1] + a1[0] * x0[2] + a1[1] * x0[3] +
                      a2[0] * x1[0] + a2[1] * x1[1] + a3[0] * x1[2] + a3[1] * x1[3] +
                      b0[0] * x2[0] + b0[1] * x2[1] + b1[0] * x2[2] + b1[1] * x2[3] +
                      b2[0] * x3[0] + b2[1] * x3[1] + b3[0] * x3[2] + b3[1] * x3[3];
            acc[r] += d * s;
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

}  // namespace

bool ggml_sycl_nvfp4_mmvq_id(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    static const bool off = getenv("GGML_SYCL_NVFP4_MMVQ") && atoi(getenv("GGML_SYCL_NVFP4_MMVQ")) == 0;
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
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

    const int64_t n_slots = ids->ne[0] * ids->ne[1];
    const int64_t n_wg    = (p.N + NV_W * NV_R - 1) / (NV_W * NV_R);
    ctx.stream()->parallel_for(
        sycl::nd_range<2>(sycl::range<2>(n_slots, n_wg * NV_W * NV_SG), sycl::range<2>(1, NV_W * NV_SG)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(NV_SG)]] { nv_kernel(p, it); });
    return true;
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
    if (tinyK) {
        const int Ki = (int) K;
        ctx.stream()->parallel_for(sycl::range<1>(nout), [=](sycl::id<1> id) {
            int64_t       o  = id[0];
            const int64_t i  = o % M; o /= M;
            const int64_t j  = o % N; o /= N;
            const int64_t i2 = o % B2;
            const int64_t i3 = o / B2;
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
                const int64_t i  = o % M; o /= M;
                const int64_t j  = o % N; o /= N;
                const int64_t i2 = o % B2;
                const int64_t i3 = o / B2;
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
