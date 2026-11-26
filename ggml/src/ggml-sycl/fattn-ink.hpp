#pragma once

#include "common.hpp"

// [a770] flash attention with an indexed bias (src[6] table, src[7] indices), see fattn-ink.cpp
bool ggml_sycl_fattn_ink_supported(const ggml_tensor * dst);
void ggml_sycl_fattn_ink(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// [a770] XMX (DPAS) prompt-processing variant for f16 K/V, see fattn-ink-xmx.cpp; false when it does not apply
bool ggml_sycl_fattn_ink_xmx(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// [a770] ESIMD decode variant (a few queries, f16 / q8_0 K/V, GQA 3), see fattn-ink-dec.cpp; false when it does not apply
bool ggml_sycl_fattn_ink_dec(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
