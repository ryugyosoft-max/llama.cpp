#ifndef GGML_SYCL_FUSED_GEMM_ESIMD_HPP
#define GGML_SYCL_FUSED_GEMM_ESIMD_HPP

#include "fused-gemm.hpp"

// The grouped (MUL_MAT_ID) dequant GEMM, written with ESIMD so the dequantized weights go from
// registers straight into the dpas A operand: no SLM, no barrier. Same inputs and outputs as the
// joint_matrix grouped kernel of the 8 x NW x 16 sub-group-NW combination of T (sycl::half or
// bfloat16): NW = 16 on Xe2 and Xe-HPC, 8 on Xe-HPG (Arc A, ARL-H). The schedule's tiles, B packed as
// [K/2][Npad][2] T, and dst through dst_rows. The weight is in the reorder (SoA) layout if
// `reordered`, else in the canonical block layout. Returns false when the shape is not covered.
template <typename block_q_t>
constexpr bool ggml_sycl_grouped_gemm_esimd_has = std::is_same_v<block_q_t, block_q8_0> ||
                                                  std::is_same_v<block_q_t, block_iq4_nl> ||
                                                  std::is_same_v<block_q_t, block_iq4_xs> ||
                                                  std::is_same_v<block_q_t, block_iq3_s> ||
                                                  std::is_same_v<block_q_t, block_iq3_xxs> ||
                                                  std::is_same_v<block_q_t, block_q2_K> ||
                                                  std::is_same_v<block_q_t, block_q3_K> ||
                                                  std::is_same_v<block_q_t, block_q4_K> ||
                                                  std::is_same_v<block_q_t, block_q5_K> ||
                                                  std::is_same_v<block_q_t, block_q6_K> ||
                                                  std::is_same_v<block_q_t, block_nvfp4> ||  // [a770]
                                                  std::is_same_v<block_q_t, block_iq2_s> ||
                                                  std::is_same_v<block_q_t, block_iq2_xxs> ||  // [a770]
                                                  std::is_same_v<block_q_t, block_iq2_xs>;

// [a770] SITU epilogue of the expert gate_up GEMM (Inkling 2 prompt batches): set by the caller of a MUL_MAT_ID
// whose scale + SITU chain it takes over (ink-fuse.cpp); the paired kernel then writes situ(scale * gate, scale * up)
// into `out` ([M/2, n slots, n tokens]: o1 floats a slot, o2 a token) instead of the GEMM result, and sets `used`
struct ggml_sycl_gg_situ {
    bool          on = false;
    float *       out = nullptr;
    const float * scale = nullptr;  // per expert
    float         ib = 0, b = 0, il = 0, l = 0;
    int64_t       o1 = 0, o2 = 0;
};
extern ggml_sycl_gg_situ g_ggml_sycl_gg_situ;
extern bool              g_ggml_sycl_gg_situ_used;

template <typename block_q_t, typename T, int NW>
bool ggml_sycl_grouped_gemm_esimd(const char * src0_dd, size_t expert_stride, const ggml_sycl_grouped_gemm_tile * tiles,
                                  const T * packed, float * dst, int M, int Npad, int K,
                                  const ggml_sycl_grouped_gemm_rows & dst_rows, bool reordered, int64_t n_tiles,
                                  dpct::queue_ptr stream, int tiled_b = 0);  // [a770] 2: tiled, tiles paired

// [a770] true when the kernel above runs for these shapes with B packed tiled: per tile, per 32-value k step, per
// NW-column dpas operand 16 x NW contiguous dwords (archs without 2D block loads; GGML_SYCL_GG_TILED_B=0 off)
// 0: no, 1: tiled, 2: tiled with the k order of each 16-value half permuted (position 2b + e holds k = 8e + b)
template <typename block_q_t, int NW>
int ggml_sycl_grouped_gemm_esimd_tiled_b(const char * src0_dd, size_t expert_stride, int M, int K, bool reordered,
                                          const void * packed, int Npad);

// GGML_SYCL_MMID_ESIMD: 1 (default) takes the ESIMD kernel above where it applies, 0 never does
bool ggml_sycl_grouped_gemm_esimd_enabled();

#endif // GGML_SYCL_FUSED_GEMM_ESIMD_HPP
