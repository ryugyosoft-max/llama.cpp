#pragma once

#include "common.hpp"

// [a770] NVFP4 expert mat-vec for a few tokens (see nvfp4-mmvq.cpp); false when the shapes do not fit
bool ggml_sycl_nvfp4_mmvq_id(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// [a770] f32 weights x a few f32 columns; false when the shapes do not fit
bool ggml_sycl_f32_gemv(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                        ggml_tensor * dst);

// [a770] f32 x f32 mat-mul with K <= 32, or M, N <= 16; false when it does not apply
bool ggml_sycl_f32_small_mm(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                            ggml_tensor * dst);

// [a770] y = src0^T src1 (- sub, broadcast over the rows) for K = 16 and one src0 matrix of at most 2048 rows, y
// contiguous; false when it does not apply (y == nullptr: only the check)
bool ggml_sycl_f32_k16_rows(sycl::queue & q, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * sub,
                            float * y);

// [a770] IQ3_XXS expert mat-vec for a few tokens; false when the shapes do not fit
bool ggml_sycl_iq3xxs_mmvq_id(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
bool ggml_sycl_iq3xxs_mmvq_id_slm(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
bool ggml_sycl_iq3xxs_mmvq_id_q8(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// [a770] IQ4_NL expert mat-vec of one token (plain blocks, f32 x); false when the shapes do not fit
bool ggml_sycl_iq4nl_mmvq_id(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
