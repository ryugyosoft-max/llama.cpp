#pragma once

#include "common.hpp"

// [a770] NVFP4 expert mat-vec for a few tokens (see nvfp4-mmvq.cpp); false when the shapes do not fit
bool ggml_sycl_nvfp4_mmvq_id(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
