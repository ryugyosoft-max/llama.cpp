#pragma once

#include "common.hpp"

// [a770] flash attention with an indexed bias (src[6] table, src[7] indices), see fattn-ink.cpp
bool ggml_sycl_fattn_ink_supported(const ggml_tensor * dst);
void ggml_sycl_fattn_ink(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
