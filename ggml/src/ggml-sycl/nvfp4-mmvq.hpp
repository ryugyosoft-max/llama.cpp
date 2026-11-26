#pragma once

#include "common.hpp"

// [a770] NVFP4 expert mat-vec for a few tokens (see nvfp4-mmvq.cpp); false when the shapes do not fit
bool ggml_sycl_nvfp4_mmvq_id(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// [a770] f32 weights x a few f32 columns; false when the shapes do not fit
bool ggml_sycl_f32_gemv(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                        ggml_tensor * dst);
