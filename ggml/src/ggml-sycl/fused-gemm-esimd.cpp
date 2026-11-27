#include "fused-gemm-esimd.hpp"
#include "gg-tables.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

// One thread owns MR rows of one expert's weight and one BN-wide tile of the schedule, over the
// whole K. Per k step (32 values) it loads the rows' stored bits, dequantizes them in registers to
// the f16 A operand of dpas (RC = 8 rows x 16 k, row major) and multiplies it with the packed B,
// which is already the dpas VNNI operand: [K/2][Npad][2] halves, NW columns a dpas.
//
// The joint_matrix kernel dequantizes into SLM and reads it back in the same sub-group, which is
// staging, not sharing; dpas takes registers, so that round trip and its barriers are gone here.
// Its K split over GGML_SYCL_GROUPED_GEMM_KSPLIT sub-groups is reproduced as sequential K ranges summed in
// the same ascending order as its tile_c reduction, and every format below rounds A exactly as its
// joint_matrix A stage does, so the output is the same bits.
//
// A weight format is a grouped_gemm_esimd_a<block, MR> with: raw, the stored bits of the MR rows for one k
// step; load(), which fetches them from the expert's slice in either layout (grouped_gemm_esimd::slice); and
// decode(), the f16 A of one row group.
// It reads the same fields as the joint_matrix A stage of its format.
//
// The kernel is built for one grouped_gemm_arch: the dpas width NW (the columns of B one dpas takes, the
// sub-group size of the joint_matrix combination it stands in for), the rows of one thread, and
// whether 2D block loads exist. Xe2 and Xe-HPC: 16 wide, 32 rows, 2D loads. Xe-HPG (Arc A, ARL-H):
// 8 wide, no 2D block messages, and 256 registers of 32 bytes, half of Xe2's file, so 16 rows: its
// 32-row accumulators alone would take half the registers.
static constexpr int GGML_SYCL_GROUPED_GEMM_KSPLIT = FG_KSPLIT;
static constexpr int GGML_SYCL_GROUPED_GEMM_BN     = GGML_SYCL_FG_BN;
static constexpr int GROUPED_GEMM_MR               = 32;  // rows of one thread on Xe2: one 2D load covers them
static constexpr int GROUPED_GEMM_RC               = 8;   // rows of one dpas
static constexpr int GROUPED_GEMM_QK               = 32;  // values of one k step

template <int NW_, int MR_, bool L2D_> struct grouped_gemm_arch {
    static constexpr int  NW  = NW_;
    static constexpr int  MR  = MR_;
    static constexpr bool L2D = L2D_;
};

using grouped_gemm_xe2   = grouped_gemm_arch<16, GROUPED_GEMM_MR, true>;
using grouped_gemm_xehpg = grouped_gemm_arch<8, 16, false>;

// An AOT build compiles each kernel only for the targets of its dpas width: GGML_SYCL_XMX_AOT_SG for
// spir64_gen, FG_AOT_SG (fused-gemm.hpp) for intel_gpu_* targets. A build without XMX (GGML_SYCL_SUPPORT_XMX
// off) compiles none of them
template <typename A> static constexpr bool grouped_gemm_built() {
#if !defined(GGML_SYCL_SUPPORT_XMX)
    return false;
#elif defined(GGML_SYCL_XMX_AOT_SG)
    return A::NW == GGML_SYCL_XMX_AOT_SG;
#elif defined(FG_AOT_SG)
    return A::NW == FG_AOT_SG;
#else
    return true;
#endif
}

namespace grouped_gemm_esimd {
using namespace sycl::ext::intel::esimd;

// f(std::integral_constant<int, I>) for I in [0, N): register selects at a runtime offset become
// indirect accesses, so loops whose index picks registers are spelled out at compile time
template <int I, int N> struct static_for {
    template <typename Fn> static ESIMD_INLINE void run(Fn & f) {
        if constexpr (I < N) {
            f(std::integral_constant<int, I>{});
            static_for<I + 1, N>::run(f);
        }
    }
};

// One field of a format's block. In the reorder (SoA) layout it is a stream of its own, `size` bytes
// a block, after `pre` bytes a block of the streams before it; in the canonical (AoS) layout it is
// `aos` bytes into the block.
struct field {
    int pre;
    int size;
    int aos;
};

// Where one thread's rows sit in an expert's slice, in either layout. nblocks counts the stored blocks
// of the slice, bpr those of one row, bs is the size of one block.
template <int MR, bool L2D> struct slice {
    const uint8_t * x;
    int             M;
    int             bpr;
    int             nblocks;
    int             m0;
    bool            aos;
    int             bs;
    int             jump = 0;  // [a770] rows MR/2.. are `jump` rows further (gate and up rows of one thread)

    // per row, the byte offset from x of byte `inner` of field f of block ib
    ESIMD_INLINE simd<uint32_t, MR> at(const field & f, const int ib, const int inner) const {
        const int             stride = aos ? bs : f.size;
        simd<uint32_t, MR> o(0, (uint32_t) (bpr * stride));
        if constexpr (MR >= 16) {
            if (jump) {
                o.template select<MR / 2, 1>(MR / 2) += (uint32_t) (jump * bpr * stride);
            }
        }
        return o + (uint32_t) ((aos ? f.aos : nblocks * f.pre) + (m0 * bpr + ib) * stride + inner);
    }

    // a field's bytes at offset `inner` start on a dword in every block (the AoS block and offset
    // are multiples of 4); the SoA streams always do
    ESIMD_INLINE bool dword_aligned(const field & f, const int inner) const {
        return !aos || (bs % 4 == 0 && (f.aos + inner) % 4 == 0);
    }

    ESIMD_INLINE simd<uint16_t, MR> u16(const field & f, const int ib, const int inner) const {
        return gather<uint16_t, MR>((const uint16_t *) x, at(f, ib, inner));
    }

    ESIMD_INLINE simd<uint32_t, MR> u32(const field & f, const int ib, const int inner) const {
        if (dword_aligned(f, inner)) {
            return gather<uint32_t, MR>((const uint32_t *) x, at(f, ib, inner));
        }
        return rows<1>(f, ib, inner);
    }

    // W dwords of each of the MR rows from byte `inner` (a multiple of 4) of field f of block ib, as
    // [row][W]. SoA with 2D block loads (L2D): one message over the stream. Otherwise the rows' dwords
    // are gathered, as [W][row], at offsets rounded down to a dword (every field starts on an even
    // byte; the SoA streams are dword aligned), shifted by 16 bits where an AoS row's block starts on
    // 2 mod 4, and transposed with strided reads.
    template <int W> ESIMD_INLINE simd<uint32_t, MR * W> rows(const field & f, const int ib, const int inner) const {
        if constexpr (L2D) {
            if (!aos) {
                const unsigned pitch = (unsigned) (bpr * f.size);
                return load_2d<uint32_t, W, MR>((const uint32_t *) (x + (size_t) nblocks * f.pre), pitch - 1, M - 1,
                                                pitch - 1, (ib * f.size + inner) / 4, m0);
            }
        }
        const simd<uint32_t, MR> o = at(f, ib, inner);
        simd<uint32_t, MR * W>   g;
        if (dword_aligned(f, inner)) {
            g = gather<uint32_t, MR * W, W>((const uint32_t *) x, o);
        } else {
            // per row: sh is 16 where the run starts on 2 mod 4, else 0; hm keeps the next dword's low
            // half only where it is needed
            const simd<uint32_t, MR> oa = o & ~3u;
            const simd<uint32_t, MR> sh = (o & 2u) << 3;
            const simd<uint32_t, MR> hm = 0u - (sh >> 4);
            simd<uint32_t, MR * W>   lo = gather<uint32_t, MR * W, W>((const uint32_t *) x, oa);
            // the dword after the run holds its last 2 bytes where a row needs it; a row that does not
            // reads its first dword again rather than past the field
            const simd<uint32_t, MR> tail = gather<uint32_t, MR>((const uint32_t *) x, oa + ((4u * W) & hm));
            auto shift = [&](auto vc) SYCL_ESIMD_FUNCTION {
                constexpr int         v = decltype(vc)::value;
                simd<uint32_t, MR> a = lo.template select<MR, 1>(v * MR);
                simd<uint32_t, MR> b;
                if constexpr (v + 1 < W) {
                    b = lo.template select<MR, 1>((v + 1) * MR);
                } else {
                    b = tail;
                }
                g.template select<MR, 1>(v * MR) = (a >> sh) | ((b << 16) & hm);
            };
            static_for<0, W>::run(shift);
        }
        if constexpr (W == 1) {
            return g;
        } else {
            simd<uint32_t, MR * W> t;
            auto row = [&](auto rc) SYCL_ESIMD_FUNCTION {
                constexpr int r = decltype(rc)::value;
                t.template select<W, 1>(r * W) = g.template select<W, MR>(r);
            };
            static_for<0, MR>::run(row);
            return t;
        }
    }
};

// A decode returns its row group's A in the order the two dpas of a k step read it, [k half][row][16
// k]: both iq formats store k and k + 16 in the same byte or grid dword half, so that order needs
// only reads with a stride, while [row][32 k] needed strided writes, which split into SIMD4.
using a_halves = simd<sycl::half, GROUPED_GEMM_RC * GROUPED_GEMM_QK>;

// f16 of the f32 product code * scale, each row's scale over its 16 values of a k half: the
// expression the joint_matrix stages evaluate before E::make rounds it
ESIMD_INLINE simd<sycl::half, GROUPED_GEMM_RC * 16> scale_half(simd<float, GROUPED_GEMM_RC * 16> v,
                                                               simd<float, GROUPED_GEMM_RC>      d) {
    v *= d.template replicate_vs_w_hs<GROUPED_GEMM_RC, 1, 16, 0>(0);
    return v;
}

// The iq4 codebook by byte, in SLM: entry b holds the values of its low and its high nibble as the
// two 16-bit halves of one dword, as T (half, or int16 for an f32 product). A read-only table every
// lane indexes, which is what SLM is for: register-indirect iselect() over the same lanes cost
// 7.3 of 12.7 ms, a 16-entry SLM table per nibble about 0.4.
template <typename T> ESIMD_INLINE void iq4_pair_table_to_slm() {
    static_assert(sizeof(T) == 2, "two values a dword");
    simd<uint32_t, 16> lo;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        lo[i] = sycl::bit_cast<uint16_t>((T) kvalues_iq4nl[i]);
    }
#pragma unroll
    for (int hi = 0; hi < 16; ++hi) {
        slm_block_store<uint32_t, 16>(hi * 64, lo | ((uint32_t) sycl::bit_cast<uint16_t>((T) kvalues_iq4nl[hi]) << 16));
    }
}

// 16 packed bytes a row; byte j holds k = j in its low and k = 16 + j in its high nibble (the order
// of fg_decode_iq4_xs and of the iq4_nl stage). One gather per byte; the low halves are k half 0,
// the high halves k half 1, each [row][16].
template <typename T>
ESIMD_INLINE simd<T, GROUPED_GEMM_RC * GROUPED_GEMM_QK> iq4_codes(simd<uint32_t, GROUPED_GEMM_RC * 4> q) {
    simd<uint32_t, GROUPED_GEMM_RC * 16>       off = q.template bit_cast_view<uint8_t>();
    simd<uint32_t, GROUPED_GEMM_RC * 16>       pr  = slm_gather<uint32_t, GROUPED_GEMM_RC * 16>(off * 4);
    auto                       pv  = pr.template bit_cast_view<T>();
    simd<T, GROUPED_GEMM_RC * GROUPED_GEMM_QK> v;
    v.template select<GROUPED_GEMM_RC * 16, 1>(0)                    = pv.template select<GROUPED_GEMM_RC * 16, 2>(0);
    v.template select<GROUPED_GEMM_RC * 16, 1>(GROUPED_GEMM_RC * 16) = pv.template select<GROUPED_GEMM_RC * 16, 2>(1);
    return v;
}
// A 2D surface: rows `pitch` bytes apart, 16-byte aligned and at least 64 bytes
constexpr bool surface_ok(const int pitch) {
    return pitch % 16 == 0 && pitch >= 64;
}

// byte i of each lane's dword, i a runtime index: a shift by a scalar, not a register pick
template <int MR> ESIMD_INLINE simd<uint32_t, MR> byte_of(simd<uint32_t, MR> w, const int i) {
    return (w >> (8 * i)) & 0xffu;
}

// one of four per-lane dwords by a runtime index, as uniform branches rather than a register pick
template <int MR> ESIMD_INLINE simd<uint32_t, MR> dword_of(simd<uint32_t, MR> * w, const int i) {
    simd<uint32_t, MR> r = w[0];
    if (i == 1) {
        r = w[1];
    } else if (i == 2) {
        r = w[2];
    } else if (i == 3) {
        r = w[3];
    }
    return r;
}

// a row group's 32 k-ordered code bytes a row as f32, in [k half][row][16 k]
ESIMD_INLINE simd<float, GROUPED_GEMM_RC * GROUPED_GEMM_QK> byte_codes(simd<uint32_t, GROUPED_GEMM_RC * 8> q) {
    auto bm = q.template bit_cast_view<uint8_t, GROUPED_GEMM_RC, GROUPED_GEMM_QK>();
    simd<float, GROUPED_GEMM_RC * GROUPED_GEMM_QK> v;
    v.template select<GROUPED_GEMM_RC * 16, 1>(0) = bm.template select<GROUPED_GEMM_RC, 1, 16, 1>(0, 0);
    v.template select<GROUPED_GEMM_RC * 16, 1>(GROUPED_GEMM_RC * 16) =
        bm.template select<GROUPED_GEMM_RC, 1, 16, 1>(0, 16);
    return v;
}

// f16 of d * code - m in f32, each row's d and m over its 16 values of a k half: the expression of
// the K-quant stages with a min
ESIMD_INLINE simd<sycl::half, GROUPED_GEMM_RC * 16> scale_min_half(simd<float, GROUPED_GEMM_RC * 16> v,
                                                                   simd<float, GROUPED_GEMM_RC>      d,
                                                                   simd<float, GROUPED_GEMM_RC>      m) {
    v = v * d.template replicate_vs_w_hs<GROUPED_GEMM_RC, 1, 16, 0>(0) -
        m.template replicate_vs_w_hs<GROUPED_GEMM_RC, 1, 16, 0>(0);
    return v;
}

// the two k halves of a row group, the code bytes times one (d, m) per row and half
ESIMD_INLINE a_halves halves_dm(simd<uint32_t, GROUPED_GEMM_RC * 8> q,
                                simd<float, GROUPED_GEMM_RC>        d0,
                                simd<float, GROUPED_GEMM_RC>        m0,
                                simd<float, GROUPED_GEMM_RC>        d1,
                                simd<float, GROUPED_GEMM_RC>        m1,
                                const float                         bias = 0.0f) {
    simd<float, GROUPED_GEMM_RC * GROUPED_GEMM_QK> c = byte_codes(q);
    if (bias != 0.0f) {
        c -= bias;
    }
    a_halves v;
    v.template select<GROUPED_GEMM_RC * 16, 1>(0) =
        scale_min_half(c.template select<GROUPED_GEMM_RC * 16, 1>(0), d0, m0);
    v.template select<GROUPED_GEMM_RC * 16, 1>(GROUPED_GEMM_RC * 16) =
        scale_min_half(c.template select<GROUPED_GEMM_RC * 16, 1>(GROUPED_GEMM_RC * 16), d1, m1);
    return v;
}

// a row group's 32 values from grid dwords (byte b of entry e is k = 4e + b) and a sign dword per
// row (bit k negates k), times d: the expression of the iq3 stages
ESIMD_INLINE a_halves grid_signed(simd<uint32_t, GROUPED_GEMM_RC * 8> ge,
                                  simd<uint32_t, GROUPED_GEMM_RC>     signs,
                                  simd<float, GROUPED_GEMM_RC>        d) {
    auto                                 gm = ge.template bit_cast_view<uint32_t, GROUPED_GEMM_RC, 8>();
    simd<uint32_t, GROUPED_GEMM_RC * 16> sg = signs.template replicate_vs_w_hs<GROUPED_GEMM_RC, 1, 16, 0>(0);
    simd<uint32_t, GROUPED_GEMM_RC * 16> k(0, 1);
    k &= 15;
    a_halves v;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        simd<uint32_t, GROUPED_GEMM_RC * 4> eh = gm.template select<GROUPED_GEMM_RC, 1, 4, 1>(0, 4 * h);
        simd<float, GROUPED_GEMM_RC * 16>   f  = eh.template bit_cast_view<uint8_t>();
        f.merge(-f, ((sg >> (k + 16 * h)) & 1) != 0);
        v.template select<GROUPED_GEMM_RC * 16, 1>(h * GROUPED_GEMM_RC * 16) = scale_half(f, d);
    }
    return v;
}
}  // namespace grouped_gemm_esimd

template <typename F, typename = void> struct gg_out_scale {
    static constexpr float v = 1.0f;
};
template <typename F> struct gg_out_scale<F, std::void_t<decltype(F::out_scale)>> {
    static constexpr float v = F::out_scale;
};

template <typename F, typename = void> struct gg_split_init {
    static constexpr bool v = false;
};
template <typename F> struct gg_split_init<F, std::void_t<decltype(F::split_init)>> {
    static constexpr bool v = F::split_init;
};
template <typename F> ESIMD_INLINE void gg_init_slm(const int lid, const int nl) {
    if constexpr (gg_split_init<F>::v) {
        F::init_slm_part(lid, nl);
    } else {
        F::init_slm();
    }
}

template <typename block_q_t, int MR = GROUPED_GEMM_MR> struct grouped_gemm_esimd_a {
    static constexpr bool supported = false;
};

// [a770] formats whose decode emits the permuted k order of iq2_codes_signed (B must be packed to match)
template <typename block_q_t>
constexpr bool gg_kperm = std::is_same_v<block_q_t, block_iq2_xs> || std::is_same_v<block_q_t, block_nvfp4> ||
                          std::is_same_v<block_q_t, block_iq2_xxs>;

// [qs 32][d], one block a k step
template <int MR> struct grouped_gemm_esimd_a<block_q8_0, MR> {
    static constexpr bool supported = true;
    static constexpr int  qk        = QK8_0;
    static constexpr bool whole     = true;  // decode_all() for the whole tile
    static constexpr int  slm_bytes = 0;
    static ESIMD_INLINE void init_slm() {}
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 8> q;
        grouped_gemm_esimd::simd<uint16_t, MR>     d;
    };

    static constexpr grouped_gemm_esimd::field QS = { 0, QK8_0, 2 }, D = { QK8_0, 2, 0 };
    static bool ok(const int K, const bool aos) { return K % qk == 0 && (aos || K >= 64); }
    struct sb_t {};
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t &, const Sl &, const int) {}
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t &, const Sl & s, const int kb, const int) {
        r.q = s.template rows<8>(QS, kb, 0);
        r.d = s.u16(D, kb, 0);
    }
    // all MR x 32 quants at once: int8 -> half, times the row's scale. q * d needs at most 19
    // significant bits, so the f32 product the joint_matrix stage rounds to half is exact and one
    // correctly rounded half multiply gives the same bits.
    static ESIMD_INLINE grouped_gemm_esimd::simd<sycl::half, MR * GROUPED_GEMM_QK> decode_all(raw & r) {
        using namespace grouped_gemm_esimd;
        simd<sycl::half, MR * GROUPED_GEMM_QK> av = r.q.template bit_cast_view<int8_t>();
        simd<sycl::half, MR>         dh = r.d.template bit_cast_view<sycl::half>();
        av *= dh.template replicate_vs_w_hs<MR, 1, GROUPED_GEMM_QK, 0>(0);
        return av;
    }
};

// [qs 16][d], one block a k step
template <int MR> struct grouped_gemm_esimd_a<block_iq4_nl, MR> {
    static constexpr bool supported = true;
    static constexpr int  qk        = QK4_NL;
    static constexpr bool whole     = false;
    static constexpr int  slm_bytes = 256 * sizeof(uint32_t);

    static ESIMD_INLINE void init_slm() { grouped_gemm_esimd::iq4_pair_table_to_slm<sycl::half>(); }
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 4> q;
        grouped_gemm_esimd::simd<sycl::half, MR>   d;
    };

    static constexpr grouped_gemm_esimd::field QS = { 0, QK4_NL / 2, 2 }, D = { QK4_NL / 2, 2, 0 };
    static bool ok(const int K, const bool aos) { return K % qk == 0 && (aos || K / 2 >= 64); }
    struct sb_t {};
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t &, const Sl &, const int) {}
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t &, const Sl & s, const int kb, const int) {
        using namespace grouped_gemm_esimd;
        r.q                     = s.template rows<4>(QS, kb, 0);
        simd<uint16_t, MR> d = s.u16(D, kb, 0);
        r.d                     = d.template bit_cast_view<sycl::half>();
    }
    // the codebook values are integers below 128, exact in half, and d * value has at most 18
    // significant bits: one correctly rounded half multiply is the stage's f32 product rounded
    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        a_halves v = iq4_codes<sycl::half>(r.q.template select<GROUPED_GEMM_RC * 4, 1>(g * GROUPED_GEMM_RC * 4));
        simd<sycl::half, GROUPED_GEMM_RC>      dg = r.d.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC);
        simd<sycl::half, GROUPED_GEMM_RC * 16> dr = dg.template replicate_vs_w_hs<GROUPED_GEMM_RC, 1, 16, 0>(0);
        v.template select<GROUPED_GEMM_RC * 16, 1>(0) *= dr;
        v.template select<GROUPED_GEMM_RC * 16, 1>(GROUPED_GEMM_RC * 16) *= dr;
        return v;
    }
};


// [a770] [d 4][qs 32] per 64 values, two k steps a block. Step j is sub-blocks 2j (k half 0) and
// 2j + 1 (k half 1); in a sub-block the low nibbles of its 8 bytes are k 0..7 and the high ones
// k 8..15. The E2M1 codes are looked up in SLM as int16 pairs (kvalues_fp4, the values doubled) by
// byte, like the iq4 codebook, and put in k order; each half is scaled by its UE4M3 scale in f32:
// x as fp16 bits x << 7 is the value * 2^-8, so ggml's ue4m3_to_fp32 (value / 2) is half(x << 7) * 128.
// [a770] In halves, k permuted (kperm: position 2b + e holds k = 8e + b of a 16-value half, B packed to match): one
// SLM dword per byte holds the E2M1 values of its two nibbles as halves (kvalues_fp4, the values doubled), so the
// gather lands in the dpas layout; each half then times its UE4M3 scale as half(x << 7) (the scale * 2^-8). Both
// factors have at most 4 significant bits and the product is at least 2^-17, so the half product is exact, as is
// the f32 product the joint_matrix stage rounds; the output is times 128.
template <int MR> struct grouped_gemm_esimd_a<block_nvfp4, MR> {
    static constexpr bool  supported = true;
    static constexpr int   qk        = QK_NVFP4;
    static constexpr bool  whole     = false;
    static constexpr float out_scale = 128.0f;
    static constexpr int   slm_bytes = 256 * sizeof(uint32_t);

    static ESIMD_INLINE void init_slm() {
        using namespace grouped_gemm_esimd;
        simd<uint32_t, 16> lo;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            lo[i] = sycl::bit_cast<uint16_t>((sycl::half) kvalues_fp4[i]);
        }
#pragma unroll
        for (int hi = 0; hi < 16; ++hi) {
            slm_block_store<uint32_t, 16>(hi * 64, lo | ((uint32_t) sycl::bit_cast<uint16_t>((sycl::half) kvalues_fp4[hi]) << 16));
        }
    }
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 4>   q;
        grouped_gemm_esimd::simd<sycl::half, MR>     d0;
        grouped_gemm_esimd::simd<sycl::half, MR>     d1;
    };

    static constexpr grouped_gemm_esimd::field QS = { 4, QK_NVFP4 / 2, 4 }, D = { 0, 4, 0 };
    static bool ok(const int K, const bool aos) { return K % qk == 0 && aos; }
    struct sb_t {};
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t &, const Sl &, const int) {}
    // the UE4M3 byte x as half(x << 7) = its value * 2^-8, 0 for the NaN code 0x7F
    static ESIMD_INLINE grouped_gemm_esimd::simd<sycl::half, MR> ue4m3h(grouped_gemm_esimd::simd<uint32_t, MR> x) {
        using namespace grouped_gemm_esimd;
        simd<uint16_t, MR> hb = (x & 0x7Fu) << 7;
        hb.merge(simd<uint16_t, MR>(0), x == 0x7Fu);
        return hb.template bit_cast_view<sycl::half>();
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t &, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        r.q                   = s.template rows<4>(QS, kb / 2, 16 * j);
        simd<uint32_t, MR> dd = s.u16(D, kb / 2, 2 * j);
        r.d0                  = ue4m3h(dd & 0xFFu);
        r.d1                  = ue4m3h((dd >> 8) & 0xFFu);
    }
    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        constexpr int RC = GROUPED_GEMM_RC;
        // bytes [row][16]; half h is bytes 8h..8h+7, gathered as [h][row][8 bytes]
        auto                    qb = r.q.template select<RC * 4, 1>(g * RC * 4).template bit_cast_view<uint8_t, RC, 16>();
        simd<uint32_t, RC * 16> off;
        auto                    om = off.template bit_cast_view<uint32_t, 2 * RC, 8>();
        om.template select<RC, 1, 8, 1>(0, 0)  = qb.template select<RC, 1, 8, 1>(0, 0);
        om.template select<RC, 1, 8, 1>(RC, 0) = qb.template select<RC, 1, 8, 1>(0, 8);
        simd<uint32_t, RC * 16> w = slm_gather<uint32_t, RC * 16>(off << 2);
        a_halves a = w.template bit_cast_view<sycl::half>();
        simd<sycl::half, RC> d0 = r.d0.template select<RC, 1>(g * RC);
        simd<sycl::half, RC> d1 = r.d1.template select<RC, 1>(g * RC);
#pragma unroll
        for (int i = 0; i < 2 * RC; ++i) {
            auto ai = a.template select<16, 1>(i * 16);
            ai      = ai * (i < RC ? d0[i % RC] : d1[i % RC]);
        }
        return a;
    }
};

// [qs 128][d 2][scales_h 2][scales_l 4] per 256 values; k step ib8 of a superblock is sub-block ib8
template <int MR> struct grouped_gemm_esimd_a<block_iq4_xs, MR> {
    static constexpr bool supported = true;
    static constexpr int  qk        = QK_K;
    static constexpr bool whole     = false;
    // int16 table and f32 products: d * (scale - 32) * value can need 24 significant bits, more
    // than a half multiply keeps
    static constexpr int  slm_bytes = 256 * sizeof(uint32_t);

    static ESIMD_INLINE void init_slm() { grouped_gemm_esimd::iq4_pair_table_to_slm<int16_t>(); }
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 4> q;
        grouped_gemm_esimd::simd<float, MR>        d;
    };
    struct sb_t {
        grouped_gemm_esimd::simd<float, MR>    d;
        grouped_gemm_esimd::simd<uint32_t, MR> sh;  // scales_h
        grouped_gemm_esimd::simd<uint32_t, MR> sl;  // scales_l, 4 bytes
    };

    static constexpr grouped_gemm_esimd::field      QS = { 0, QK_K / 2, 8 }, D = { QK_K / 2, 2, 0 },
                                                    SH = { QK_K / 2 + 2, 2, 2 }, SL = { QK_K / 2 + 4, 4, 4 };
    static bool ok(const int K, const bool) { return K % qk == 0; }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace grouped_gemm_esimd;
        simd<uint16_t, MR> dh = s.u16(D, ib, 0);
        sb.d  = simd<sycl::half, MR>(dh.template bit_cast_view<sycl::half>());
        sb.sh = s.u16(SH, ib, 0);
        sb.sl = s.u32(SL, ib, 0);
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        r.q = s.template rows<4>(QS, kb / 8, 16 * j);
        // d * (6-bit scale - 32), in f32 as the stage computes it
        simd<int32_t, MR> sc = simd<int32_t, MR>(((sb.sl >> (4 * j)) & 0xf) | (((sb.sh >> (2 * j)) & 3) << 4)) - 32;
        r.d = sb.d * simd<float, MR>(sc);
    }

    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        simd<int16_t, GROUPED_GEMM_RC * GROUPED_GEMM_QK> c =
            iq4_codes<int16_t>(r.q.template select<GROUPED_GEMM_RC * 4, 1>(g * GROUPED_GEMM_RC * 4));
        simd<float, GROUPED_GEMM_RC> dg = r.d.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC);
        a_halves                     v;
        v.template select<GROUPED_GEMM_RC * 16, 1>(0) = scale_half(c.template select<GROUPED_GEMM_RC * 16, 1>(0), dg);
        v.template select<GROUPED_GEMM_RC * 16, 1>(GROUPED_GEMM_RC * 16) =
            scale_half(c.template select<GROUPED_GEMM_RC * 16, 1>(GROUPED_GEMM_RC * 16), dg);
        return v;
    }
};

// [qs 64][qh 8][signs 32][d 2, scales 4] per 256 values. Value k of sub-block ib8 is byte k % 4 of
// grid entry k / 4, the entry index being qs[k / 4] with bit 8 from qh bit k / 4, negated where bit
// k of the sub-block's sign dword is set; times d * (1 + 2 * 4-bit scale)
template <int MR> struct grouped_gemm_esimd_a<block_iq3_s, MR> {
    static constexpr bool supported = true;
    static constexpr int  qk        = QK_K;
    static constexpr bool whole     = false;
    // the 512-entry grid in SLM, read by every lane: the global gather of it cost 2.4x the kernel
    static constexpr int  slm_bytes = 512 * sizeof(uint32_t);
    static ESIMD_INLINE void init_slm() {
        using namespace grouped_gemm_esimd;
#pragma unroll
        for (int i = 0; i < 512; i += 64) {
            slm_block_store<uint32_t, 64>(i * 4, block_load<uint32_t, 64>(iq3s_grid + i));
        }
    }
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 2> q;      // [row][8 qs bytes]
        grouped_gemm_esimd::simd<uint32_t, MR>     qh;     // the sub-block's qh byte
        grouped_gemm_esimd::simd<uint32_t, MR>     signs;  // the sub-block's 32 sign bits
        grouped_gemm_esimd::simd<float, MR>        d;
    };
    // d and the scale bytes are a block's, kept over its k steps; the sign dword and the qh byte of
    // a k step are a 2D load each at that step's column, so no register is picked by a runtime index
    struct sb_t {
        grouped_gemm_esimd::simd<float, MR>    d;
        grouped_gemm_esimd::simd<uint32_t, MR> sc;  // the 4 scale bytes
    };
    // the SoA stream {d, scales} is d and scales of the block in AoS, which are not adjacent there: MS
    // reads the scales at their SoA offset 2 in the stream, which is AoS offset 2 past 104
    static constexpr int             META = QK_K / 4 + QK_K / 32 + QK_K / 8;
    static constexpr grouped_gemm_esimd::field QS = { 0, QK_K / 4, 2 }, QH = { QK_K / 4, QK_K / 32, 2 + QK_K / 4 },
                                               SG = { QK_K / 4 + QK_K / 32, QK_K / 8, 2 + QK_K / 4 + QK_K / 32 },
                                               MD = { META, 2 + IQ3S_N_SCALE, 0 },
                                               MS = { META, 2 + IQ3S_N_SCALE, META };
    // the SoA qh and signs streams are 2D surfaces: their row pitches must be 16-byte aligned
    static bool ok(const int K, const bool aos) {
        return K % qk == 0 && (aos || ((K / QK_K * 8) % 16 == 0 && K / QK_K * 8 >= 64));
    }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace grouped_gemm_esimd;
        simd<uint16_t, MR> dh = s.u16(MD, ib, 0);
        simd<uint32_t, MR> s0 = s.u16(MS, ib, 2);
        simd<uint32_t, MR> s1 = s.u16(MS, ib, 4);
        sb.d  = simd<sycl::half, MR>(dh.template bit_cast_view<sycl::half>());
        sb.sc = s0 | (s1 << 16);
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        const int ib = kb / 8;
        r.q     = s.template rows<2>(QS, ib, 8 * j);
        r.qh    = (s.template rows<1>(QH, ib, 4 * (j / 4)) >> (8 * (j % 4))) & 0xffu;
        r.signs = s.template rows<1>(SG, ib, 4 * j);
        r.d     = sb.d * simd<float, MR>(simd<int32_t, MR>(1 + 2 * ((sb.sc >> (4 * j)) & 0xf)));
    }

    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        // the 8 grid entries of each of the row group's rows
        simd<uint16_t, GROUPED_GEMM_RC * 8> qb =
            r.q.template select<GROUPED_GEMM_RC * 2, 1>(g * GROUPED_GEMM_RC * 2).template bit_cast_view<uint8_t>();
        simd<uint32_t, GROUPED_GEMM_RC>     qr = r.qh.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC);
        simd<uint32_t, GROUPED_GEMM_RC * 8> qh = qr.template replicate_vs_w_hs<GROUPED_GEMM_RC, 1, 8, 0>(0);
        simd<uint32_t, GROUPED_GEMM_RC * 8> j(0, 1);
        j &= 7;
        simd<uint32_t, GROUPED_GEMM_RC * 8> idx = simd<uint32_t, GROUPED_GEMM_RC * 8>(qb) | (((qh >> j) & 1) << 8);
        simd<uint32_t, GROUPED_GEMM_RC * 8> ge  = slm_gather<uint32_t, GROUPED_GEMM_RC * 8>(idx * 4);
        return grid_signed(ge, r.signs.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC),
                           r.d.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC));
    }
};

// The K-quants and iq3_xxs: a 256-value superblock, k step j its sub-block j. Their value bytes for
// a k step are one rectangle of a stream, in k order after a shift and a mask per dword; scales,
// mins and d are the block's and are loaded once per block.

// [qs 128][scales 12][dm]: value l of sub-block j is nibble j & 1 of byte 32 (j / 2) + l, times
// dall * scale_j, minus dmin * min_j (6-bit scale and min, get_scale_min_k4)
template <int MR> struct grouped_gemm_esimd_a<block_q4_K, MR> {
    static constexpr bool supported = true;
    static constexpr int  qk        = QK_K;
    static constexpr bool whole     = false;
    static constexpr int  slm_bytes = 0;
    static ESIMD_INLINE void init_slm() {}
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 8> q;
        grouped_gemm_esimd::simd<float, MR>        d, m;
    };
    struct sb_t {
        grouped_gemm_esimd::simd<uint32_t, MR> sc[3];  // the 12 scale bytes
        grouped_gemm_esimd::simd<float, MR>    dall, dmin;
    };

    static constexpr grouped_gemm_esimd::field QS = { 0, QK_K / 2, 16 }, SC = { QK_K / 2, K_SCALE_SIZE, 4 },
                                               DM = { QK_K / 2 + K_SCALE_SIZE, 4, 0 };

    static bool ok(const int K, const bool aos) {
        return K % qk == 0 && (aos || grouped_gemm_esimd::surface_ok(K / 2));
    }

    template <typename Sl>
    static ESIMD_INLINE void load_sb(sb_t &                            sb,
                                     const Sl &                        s,
                                     const int                         ib,
                                     const grouped_gemm_esimd::field & sc  = SC,
                                     const grouped_gemm_esimd::field & dmf = DM) {
        using namespace grouped_gemm_esimd;
#pragma unroll
        for (int w = 0; w < 3; ++w) {
            sb.sc[w] = s.u32(sc, ib, 4 * w);
        }
        simd<uint32_t, MR> dm = s.u32(dmf, ib, 0);
        auto                  dh = dm.template bit_cast_view<sycl::half>();
        sb.dall                  = simd<sycl::half, MR>(dh.template select<MR, 2>(0));
        sb.dmin                  = simd<sycl::half, MR>(dh.template select<MR, 2>(1));
    }
    // get_scale_min_k4 for sub-block j over the lanes
    static ESIMD_INLINE void scale_min(sb_t &                                sb,
                                       const int                             j,
                                       grouped_gemm_esimd::simd<float, MR> & d,
                                       grouped_gemm_esimd::simd<float, MR> & m) {
        using namespace grouped_gemm_esimd;
        simd<uint32_t, MR> sc, mb;
        if (j < 4) {
            sc = byte_of(sb.sc[0], j) & 63;
            mb = byte_of(sb.sc[1], j) & 63;
        } else {
            sc = (byte_of(sb.sc[2], j - 4) & 0xf) | ((byte_of(sb.sc[0], j - 4) >> 6) << 4);
            mb = (byte_of(sb.sc[2], j - 4) >> 4) | ((byte_of(sb.sc[1], j - 4) >> 6) << 4);
        }
        d = sb.dall * simd<float, MR>(sc);
        m = sb.dmin * simd<float, MR>(mb);
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        r.q = (s.template rows<8>(QS, kb / 8, 32 * (j / 2)) >> (4 * (j & 1))) & 0x0F0F0F0Fu;
        scale_min(sb, j, r.d, r.m);
    }

    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        simd<float, GROUPED_GEMM_RC> d = r.d.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC),
                                     m = r.m.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC);
        return halves_dm(r.q.template select<GROUPED_GEMM_RC * 8, 1>(g * GROUPED_GEMM_RC * 8), d, m, d, m);
    }
};

// [qs 128][qh 32][scales 12][dm]: q4_K plus bit j of qh byte l as 16
template <int MR> struct grouped_gemm_esimd_a<block_q5_K, MR> {
    using q4                           = grouped_gemm_esimd_a<block_q4_K, MR>;
    static constexpr bool supported = true;
    static constexpr int  qk        = QK_K;
    static constexpr bool whole     = false;
    static constexpr int  slm_bytes = 0;
    static ESIMD_INLINE void init_slm() {}
    using raw  = typename q4::raw;
    using sb_t = typename q4::sb_t;
    static constexpr grouped_gemm_esimd::field QS = { 0, QK_K / 2, 48 }, QH = { QK_K / 2, QK_K / 8, 16 },
                                               SC = { QK_K / 2 + QK_K / 8, K_SCALE_SIZE, 4 },
                                               DM = { QK_K / 2 + QK_K / 8 + K_SCALE_SIZE, 4, 0 };
    static bool ok(const int K, const bool aos) {
        return K % qk == 0 && (aos || (grouped_gemm_esimd::surface_ok(K / 2) && grouped_gemm_esimd::surface_ok(K / 8)));
    }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) { q4::load_sb(sb, s, ib, SC, DM); }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        const int                 ib = kb / 8;
        simd<uint32_t, MR * 8> qh = s.template rows<8>(QH, ib, 0);
        r.q = ((s.template rows<8>(QS, ib, 32 * (j / 2)) >> (4 * (j & 1))) & 0x0F0F0F0Fu) |
              (((qh >> j) & 0x01010101u) << 4);
        q4::scale_min(sb, j, r.d, r.m);
    }

    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        return q4::template decode<g>(r);
    }
};

// [ql 128][qh 64][scales 16][d]: sub-block j is quarter r = j % 4 of half h = j / 4; value l is
// nibble r >> 1 of ql byte 64h + 32 (r & 1) + l with bits 2r, 2r+1 of qh byte 32h + l above it,
// minus 32, times d * the int8 scale 2j + l / 16
template <int MR> struct grouped_gemm_esimd_a<block_q6_K, MR> {
    static constexpr bool supported = true;
    static constexpr int  qk        = QK_K;
    static constexpr bool whole     = false;
    static constexpr int  slm_bytes = 0;
    static ESIMD_INLINE void init_slm() {}
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 8> q;
        grouped_gemm_esimd::simd<float, MR>        d0, d1;  // per k half
    };
    struct sb_t {
        grouped_gemm_esimd::simd<uint32_t, MR> sc[4];  // the 16 int8 scales
        grouped_gemm_esimd::simd<float, MR>    d;
    };

    static constexpr grouped_gemm_esimd::field QL = { 0, QK_K / 2, 0 }, QH = { QK_K / 2, QK_K / 4, QK_K / 2 },
                                               SC = { QK_K / 2 + QK_K / 4, QK_K / 16, QK_K / 2 + QK_K / 4 },
                                               D  = { QK_K / 2 + QK_K / 4 + QK_K / 16, 2,
                                                      QK_K / 2 + QK_K / 4 + QK_K / 16 };
    static bool ok(const int K, const bool aos) {
        return K % qk == 0 && (aos || (grouped_gemm_esimd::surface_ok(K / 2) && grouped_gemm_esimd::surface_ok(K / 4)));
    }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace grouped_gemm_esimd;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            sb.sc[w] = s.u32(SC, ib, 4 * w);
        }
        simd<uint16_t, MR> dh = s.u16(D, ib, 0);
        sb.d = simd<sycl::half, MR>(dh.template bit_cast_view<sycl::half>());
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        const int ib = kb / 8, h = j / 4, q = j % 4;
        simd<uint32_t, MR * 8> ql = s.template rows<8>(QL, ib, 64 * h + 32 * (q & 1));
        simd<uint32_t, MR * 8> qh = s.template rows<8>(QH, ib, 32 * h);
        r.q = ((ql >> (4 * (q >> 1))) & 0x0F0F0F0Fu) | (((qh >> (2 * q)) & 0x03030303u) << 4);
        // scales 2j and 2j + 1: bytes 2 (j % 2) and 2 (j % 2) + 1 of dword j / 2, sign extended
        simd<uint32_t, MR> w  = dword_of(sb.sc, j / 2);
        simd<int32_t, MR>  s0 = simd<int32_t, MR>(w << (24 - 16 * (j % 2))) >> 24;
        simd<int32_t, MR>  s1 = simd<int32_t, MR>(w << (16 - 16 * (j % 2))) >> 24;
        r.d0 = sb.d * simd<float, MR>(s0);
        r.d1 = sb.d * simd<float, MR>(s1);
    }

    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        simd<float, GROUPED_GEMM_RC> z = 0.0f;
        return halves_dm(r.q.template select<GROUPED_GEMM_RC * 8, 1>(g * GROUPED_GEMM_RC * 8),
                         r.d0.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC), z,
                         r.d1.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC), z, 32.0f);
    }
};

// [qs 64][scales 16][dm]: value l of sub-block j is bits 2 (j % 4) of byte 32 (j / 4) + l, times
// d * (scale & 15), minus dmin * (scale >> 4), scale byte 2j + l / 16
template <int MR> struct grouped_gemm_esimd_a<block_q2_K, MR> {
    static constexpr bool supported = true;
    static constexpr int  qk        = QK_K;
    static constexpr bool whole     = false;
    static constexpr int  slm_bytes = 0;
    static ESIMD_INLINE void init_slm() {}
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 8> q;
        grouped_gemm_esimd::simd<float, MR>        d0, m0, d1, m1;
    };
    struct sb_t {
        grouped_gemm_esimd::simd<uint32_t, MR> sc[4];
        grouped_gemm_esimd::simd<float, MR>    d, dmin;
    };

    static constexpr grouped_gemm_esimd::field QS = { 0, QK_K / 4, QK_K / 16 }, SC = { QK_K / 4, QK_K / 16, 0 },
                                               DM = { QK_K / 4 + QK_K / 16, 4, QK_K / 4 + QK_K / 16 };

    static bool ok(const int K, const bool aos) {
        return K % qk == 0 && (aos || grouped_gemm_esimd::surface_ok(K / 4));
    }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace grouped_gemm_esimd;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            sb.sc[w] = s.u32(SC, ib, 4 * w);
        }
        simd<uint32_t, MR> dm = s.u32(DM, ib, 0);
        auto                  dh = dm.template bit_cast_view<sycl::half>();
        sb.d                     = simd<sycl::half, MR>(dh.template select<MR, 2>(0));
        sb.dmin                  = simd<sycl::half, MR>(dh.template select<MR, 2>(1));
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        r.q = (s.template rows<8>(QS, kb / 8, 32 * (j / 4)) >> (2 * (j % 4))) & 0x03030303u;
        simd<uint32_t, MR> w  = dword_of(sb.sc, j / 2);
        simd<uint32_t, MR> s0 = byte_of(w, 2 * (j % 2)), s1 = byte_of(w, 2 * (j % 2) + 1);
        r.d0 = sb.d * simd<float, MR>(s0 & 0xf);
        r.m0 = sb.dmin * simd<float, MR>(s0 >> 4);
        r.d1 = sb.d * simd<float, MR>(s1 & 0xf);
        r.m1 = sb.dmin * simd<float, MR>(s1 >> 4);
    }

    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        return halves_dm(r.q.template select<GROUPED_GEMM_RC * 8, 1>(g * GROUPED_GEMM_RC * 8),
                         r.d0.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC),
                         r.m0.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC),
                         r.d1.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC),
                         r.m1.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC));
    }
};

// [qs 64][hmask 32][scales 12][d]: q2_K's 2 bits, minus 4 where bit j of hmask byte l is clear,
// times d * (6-bit scale - 32), scale s = 2j + l / 16 split over bytes s % 8 and 8 + s % 4
template <int MR> struct grouped_gemm_esimd_a<block_q3_K, MR> {
    static constexpr bool supported = true;
    static constexpr int  qk        = QK_K;
    static constexpr bool whole     = false;
    static constexpr int  slm_bytes = 0;
    static ESIMD_INLINE void init_slm() {}
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 8> q;
        grouped_gemm_esimd::simd<float, MR>        d0, d1;
    };
    struct sb_t {
        grouped_gemm_esimd::simd<uint32_t, MR> sc[4];  // 12 scale bytes, sc[3] unused
        grouped_gemm_esimd::simd<float, MR>    d;
    };

    static constexpr grouped_gemm_esimd::field QS = { 0, QK_K / 4, QK_K / 8 }, HM = { QK_K / 4, QK_K / 8, 0 },
                                               SC = { QK_K / 4 + QK_K / 8, 12, QK_K / 4 + QK_K / 8 },
                                               D  = { QK_K / 4 + QK_K / 8 + 12, 2, QK_K / 4 + QK_K / 8 + 12 };
    static bool ok(const int K, const bool aos) {
        return K % qk == 0 && (aos || (grouped_gemm_esimd::surface_ok(K / 4) && grouped_gemm_esimd::surface_ok(K / 8)));
    }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace grouped_gemm_esimd;
#pragma unroll
        for (int w = 0; w < 3; ++w) {
            sb.sc[w] = s.u32(SC, ib, 4 * w);
        }
        sb.sc[3] = 0;
        simd<uint16_t, MR> dh = s.u16(D, ib, 0);
        sb.d = simd<sycl::half, MR>(dh.template bit_cast_view<sycl::half>());
    }

    static ESIMD_INLINE grouped_gemm_esimd::simd<float, MR> scale(sb_t & sb, const int sidx) {
        using namespace grouped_gemm_esimd;
        simd<uint32_t, MR> lo = (byte_of(dword_of(sb.sc, (sidx % 8) / 4), sidx % 4) >> (4 * (sidx / 8))) & 0xf;
        simd<uint32_t, MR> hi = (byte_of(sb.sc[2], sidx % 4) >> (2 * (sidx / 4))) & 3;
        return sb.d * simd<float, MR>(simd<int32_t, MR>(lo | (hi << 4)) - 32);
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        const int                 ib = kb / 8;
        simd<uint32_t, MR * 8> hm = s.template rows<8>(HM, ib, 0);
        r.q = ((s.template rows<8>(QS, ib, 32 * (j / 4)) >> (2 * (j % 4))) & 0x03030303u) |
              (((hm >> j) & 0x01010101u) << 2);
        r.d0 = scale(sb, 2 * j);
        r.d1 = scale(sb, 2 * j + 1);
    }

    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        simd<float, GROUPED_GEMM_RC> z = 0.0f;
        return halves_dm(r.q.template select<GROUPED_GEMM_RC * 8, 1>(g * GROUPED_GEMM_RC * 8),
                         r.d0.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC), z,
                         r.d1.template select<GROUPED_GEMM_RC, 1>(g * GROUPED_GEMM_RC), z, 4.0f);
    }
};

// [qs 96][d]: per sub-block j, 8 grid indices at 8j and an aux dword at 64 + 4j whose 4 x 7 bits
// are sign bytes of ksigns_iq2xs and whose top 4 bits scale d * (0.5 + s) * 0.5. ksigns_iq2xs[i] is
// i with the parity of its 7 bits as bit 7, so the sign bytes are computed, not looked up.
// [a770] Decoded in halves from two SLM tables: the grid entry as 4 halves (one qword gather a row and entry) and
// the 7-bit sign index as 8 half sign masks (two qwords), XORed on; then times the integer 1 + 2 s (exact: a
// grid byte times it is at most 62 * 31 < 2048) and the block's d, one rounding, so A is 4 times the f32
// expression rounded once (the bits of the f32 decode, which put d * (0.5 + s) * 0.5 first); the 4 is taken off
// the f32 output (out_scale). The f32 decode with its per-value sign tests took 85 % of the GEMM.
template <int MR> struct grouped_gemm_esimd_a<block_iq3_xxs, MR> {
    static constexpr bool  supported = true;
    static constexpr int   qk        = QK_K;
    static constexpr bool  whole     = false;
    static constexpr float out_scale = 0.25f;
    static constexpr int   GRID      = 0;      // 256 qwords
    static constexpr int   SIGN      = 2048;   // 128 x 2 qwords
    static constexpr int   slm_bytes = 4096;
    static ESIMD_INLINE void init_slm() {
        using namespace grouped_gemm_esimd;
        const uint32_t * g  = (const uint32_t *) gg_iq3xxs_grid_h;
        const uint32_t * sg = (const uint32_t *) gg_ksigns_h;
#pragma unroll
        for (int i = 0; i < 512; i += 64) {
            slm_block_store<uint32_t, 64>(GRID + i * 4, block_load<uint32_t, 64>(g + i));
            slm_block_store<uint32_t, 64>(SIGN + i * 4, block_load<uint32_t, 64>(sg + i));
        }
    }
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 2>   q;  // [row][8 grid indices]
        grouped_gemm_esimd::simd<uint32_t, MR>       aux;
        grouped_gemm_esimd::simd<sycl::half, MR>     m;  // 1 + 2 s
        grouped_gemm_esimd::simd<sycl::half, MR>     d;
    };
    struct sb_t {
        grouped_gemm_esimd::simd<sycl::half, MR> d;
    };

    static constexpr grouped_gemm_esimd::field QS = { 0, 3 * QK_K / 8, 2 }, D = { 3 * QK_K / 8, 2, 0 };

    // reordered (not aos): the 16-row tiled layout, Xe-HPG (16 rows a thread) only
    static bool ok(const int K, const bool aos) { return K % qk == 0 && (aos || MR == 16); }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace grouped_gemm_esimd;
        if constexpr (MR == 16) {
            if (!s.aos) {
#pragma unroll
                for (int hf = 0; hf < 2; ++hf) {
                    const int       row = s.m0 + hf * 8 + (hf ? s.jump : 0);
                    const uint8_t * blk = s.x + ((size_t) (row / 16) * s.bpr + ib) * 1568;
                    simd<uint32_t, 4> dd = block_load<uint32_t, 4>((const uint32_t *) (blk + (row % 16) * 2), overaligned_tag<16>{});
                    sb.d.template select<8, 1>(hf * 8) = dd.template bit_cast_view<sycl::half>();
                }
                return;
            }
        }
        simd<uint16_t, MR> dh = s.u16(D, ib, 0);
        sb.d = dh.template bit_cast_view<sycl::half>();
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        const int ib = kb / 8;
        if constexpr (MR == 16) {
            if (!s.aos) {
                // [a770] the 16-row tiled layout (reorder_qw_iq3_tile16): per (16 rows, superblock) 1568 bytes, d
                // [16 halves], qs [8 steps][16 rows][8 bytes], aux [8][16][4 bytes]. Rows 0..7 and 8..15 of the
                // thread as two 8-row halves (their own blocks with the SITU row jump): four block loads, no gathers.
#pragma unroll
                for (int hf = 0; hf < 2; ++hf) {
                    const int       row = s.m0 + hf * 8 + (hf ? s.jump : 0);
                    const uint8_t * blk = s.x + ((size_t) (row / 16) * s.bpr + ib) * 1568 + (row % 16) * 0;
                    const int       rr  = row % 16;
                    r.q.template select<16, 1>(hf * 16) =
                        block_load<uint32_t, 16>((const uint32_t *) (blk + 32 + j * 128 + rr * 8), overaligned_tag<16>{});
                    r.aux.template select<8, 1>(hf * 8) =
                        block_load<uint32_t, 8>((const uint32_t *) (blk + 1056 + j * 64 + rr * 4), overaligned_tag<16>{});
                }
                r.m = simd<sycl::half, MR>(simd<uint16_t, MR>(((r.aux >> 28) << 1) | 1u));
                r.d = sb.d;
                return;
            }
        }
        r.q   = s.template rows<2>(QS, ib, 8 * j);
        r.aux = s.template rows<1>(QS, ib, 64 + 4 * j);
        r.m   = simd<sycl::half, MR>(simd<uint16_t, MR>(((r.aux >> 28) << 1) | 1u));
        r.d   = sb.d;
    }

    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        constexpr int RC = GROUPED_GEMM_RC;
        // grid offsets, lanes [k half][row][entry]
        simd<uint32_t, RC * 2> qd = r.q.template select<RC * 2, 1>(g * RC * 2);
        auto                   qb = qd.template bit_cast_view<uint8_t, RC, 8>();
        simd<uint32_t, RC * 8> go;
        go.template select<RC * 4, 1>(0)      = qb.template select<RC, 1, 4, 1>(0, 0);
        go.template select<RC * 4, 1>(RC * 4) = qb.template select<RC, 1, 4, 1>(0, 4);
        go                                    = (go << 3) + (uint32_t) GRID;
        // sign offsets, lanes [k half][row][sign byte of the half][qword]
        simd<uint32_t, RC>     ax = r.aux.template select<RC, 1>(g * RC);
        simd<uint32_t, RC * 8> so;
        auto                   sv = so.template bit_cast_view<uint32_t, 2 * RC, 4>();
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            simd<uint32_t, RC> si = (((ax >> (7 * il)) & 127u) << 4) + (uint32_t) SIGN;
            sv.template select<RC, 1, 1, 1>((il / 2) * RC, (il % 2) * 2)     = si;
            sv.template select<RC, 1, 1, 1>((il / 2) * RC, (il % 2) * 2 + 1) = si + 8u;
        }
        simd<uint64_t, RC * 8> v  = slm_gather<uint64_t, RC * 8>(go);
        simd<uint64_t, RC * 8> sm = slm_gather<uint64_t, RC * 8>(so);
        v ^= sm;
        a_halves a = v.template bit_cast_view<sycl::half>();
        simd<sycl::half, RC> m = r.m.template select<RC, 1>(g * RC);
        simd<sycl::half, RC> d = r.d.template select<RC, 1>(g * RC);
#pragma unroll
        for (int i = 0; i < 2 * RC; ++i) {
            auto ai = a.template select<16, 1>(i * 16);
            ai      = ai * m[i % RC];
            ai      = ai * d[i % RC];
        }
        return a;
    }
};

// [a770] the iq2_xxs and iq2_xs grids hold only the bytes 8, 25 and 43: in SLM as 2-bit codes, 16 bits an entry
template <int N> ESIMD_INLINE void iq2_grid_codes_to_slm(const uint64_t * grid) {
    using namespace grouped_gemm_esimd;
#pragma unroll 1
    for (int i = 0; i < N; i += 64) {
        simd<uint32_t, 128> gw  = block_load<uint32_t, 128>((const uint32_t *) grid + 2 * i);
        simd<uint16_t, 512> b16 = gw.template bit_cast_view<uint8_t>();
        simd<uint16_t, 512> c   = 0;
        c.merge(simd<uint16_t, 512>(1), b16 > 8);
        c.merge(simd<uint16_t, 512>(2), b16 > 25);
        simd<uint16_t, 64> acc = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            acc |= simd<uint16_t, 64>(c.template select<64, 8>(k)) << (2 * k);
        }
        slm_block_store<uint32_t, 32>(i * 2, acc.template bit_cast_view<uint32_t>());
    }
}

// [a770] a row group's 32 values from 4 grid entries a row ([row][4], 2-bit codes), the sign dword of each row
// (bit 8l + b negates value 8l + b) and the scales of the two k halves
// The k order within each 16-value half is permuted for the IQ2 formats (kperm): position 2b + e holds value b of
// grid entry e (k = 8e + b), so that the 8 values of an entry are computed for all rows at once with contiguous
// writes; the natural order needed a stride-8 destination, which the EU splits into single-element moves (over 600
// of them a k step). B is packed with the same permutation (ggml_sycl_grouped_gemm_esimd_tiled_b returns 2).
ESIMD_INLINE grouped_gemm_esimd::a_halves iq2_codes_signed(grouped_gemm_esimd::simd<uint32_t, GROUPED_GEMM_RC * 4> idx,
                                                           grouped_gemm_esimd::simd<uint32_t, GROUPED_GEMM_RC>     sgr,
                                                           grouped_gemm_esimd::simd<float, GROUPED_GEMM_RC>        d0,
                                                           grouped_gemm_esimd::simd<float, GROUPED_GEMM_RC>        d1) {
    using namespace grouped_gemm_esimd;
    constexpr int           RC = GROUPED_GEMM_RC;
    simd<uint32_t, RC * 4>  w  = slm_gather<uint32_t, RC * 4>((idx >> 1) * 4);
    w                          = (w >> ((idx & 1u) * 16)) & 0xffffu;
    auto                    wm = w.template bit_cast_view<uint32_t, RC, 4>();
    // lanes of a half: L = 16 b + 2 row + e
    simd<uint32_t, RC * 16> ln(0, 1);
    const simd<uint32_t, RC * 16> bsh = (ln >> 4) * 2u;               // 2 b: the code's bit offset
    const simd<uint32_t, RC * 16> ssh = ((ln & 1u) * 8u) + (ln >> 4);  // 8 e + b: the sign's bit
    simd<uint32_t, RC * 2> sgl = sgr.template replicate_vs_w_hs<RC, 1, 2, 0>(0);  // [row][e]
    a_halves v;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        simd<uint32_t, RC * 2>  wh = wm.template select<RC, 1, 2, 1>(0, 2 * h);  // [row][e]
        simd<uint32_t, RC * 16> c  = (wh.template replicate<8>() >> bsh) & 3u;
        simd<float, RC * 16>    f  = simd<float, RC * 16>(8u + 17u * c + (c >> 1));
        simd<uint32_t, RC * 16> sb = (sgl.template replicate<8>() >> (ssh + 16 * h)) & 1u;
        f.merge(-f, sb != 0);
        simd<float, RC * 2>  dl = (h ? d1 : d0).template replicate_vs_w_hs<RC, 1, 2, 0>(0);
        simd<sycl::half, RC * 16> t = f * dl.template replicate<8>();
        // [b][row][e pair] -> [row][b][e pair]: an 8 x 8 transpose of dwords
        auto td = t.template bit_cast_view<uint32_t>();
        auto vd = v.template bit_cast_view<uint32_t>();
#pragma unroll
        for (int r = 0; r < RC; ++r) {
            vd.template select<8, 1>(h * RC * 8 + r * 8) = td.template select<8, RC>(r);
        }
    }
    return v;
}

// ksigns_iq2xs[s] for 7-bit s: s with the parity of its bits as bit 7
template <int N> ESIMD_INLINE grouped_gemm_esimd::simd<uint32_t, N> iq2_sign_byte(grouped_gemm_esimd::simd<uint32_t, N> s) {
    using namespace grouped_gemm_esimd;
    return s | ((cbit(s) & 1u) << 7);
}

// [a770] [d 2][qs 64: 32 grid low bytes, 32 sign bytes][qh 8][scales 8] per 256 values, AoS only. Sub-block j
// (32 values): entry l = qs[4j + l] | (qh[j] bits 2l..2l+1) << 8 gives 8 values, value 8l + b negated by bit
// 8l + b of the sign dword at 32 + 4j; times d * (0.5 + nibble) * 0.25, the low nibble of scales[j] for l = 0, 1
// and the high one for l = 2, 3. The grid's bytes are 8, 25 or 43, kept in SLM as 2-bit codes (2 KB, not 8).
// [a770] Decoded in halves like IQ3_XXS: the grid entry (10-bit index) as 8 halves and the sign byte as 8 half sign
// masks from SLM tables (gg-tables.hpp), XORed, times the exact 1 + 2 s and d (one rounding: the bits of the f32
// d * (0.5 + s) * 0.25 * code), output times 1/8. Natural k order (no kperm). The tables are 20 KB, each thread of
// the work-group copies its share.
template <int MR> struct grouped_gemm_esimd_a<block_iq2_s, MR> {
    static constexpr bool  supported  = true;
    static constexpr int   qk         = QK_K;
    static constexpr bool  whole      = false;
    static constexpr float out_scale  = 0.125f;
    static constexpr bool  split_init = true;
    static constexpr int   GRID       = 0;      // 1024 x 16 bytes
    static constexpr int   SIGN       = 16384;  // 256 x 16 bytes
    static constexpr int   slm_bytes  = 16384 + 4096;
    static ESIMD_INLINE void init_slm() { init_slm_part(0, 1); }
    static ESIMD_INLINE void init_slm_part(const int lid, const int nl) {
        using namespace grouped_gemm_esimd;
        const uint32_t * g  = (const uint32_t *) gg_iq2s_grid_h;
        const uint32_t * sg = (const uint32_t *) gg_signs8_h;
        for (int i = lid * 64; i < 4096; i += nl * 64) {
            slm_block_store<uint32_t, 64>(GRID + i * 4, block_load<uint32_t, 64>(g + i));
        }
        for (int i = lid * 64; i < 1024; i += nl * 64) {
            slm_block_store<uint32_t, 64>(SIGN + i * 4, block_load<uint32_t, 64>(sg + i));
        }
    }
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR>   q;      // the 4 grid low bytes
        grouped_gemm_esimd::simd<uint32_t, MR>   qh;     // the sub-block's qh byte
        grouped_gemm_esimd::simd<uint32_t, MR>   signs;  // its 4 sign bytes
        grouped_gemm_esimd::simd<sycl::half, MR> m0, m1; // 1 + 2 s of the two halves
        grouped_gemm_esimd::simd<sycl::half, MR> d;
    };
    struct sb_t {
        grouped_gemm_esimd::simd<sycl::half, MR> d;
        grouped_gemm_esimd::simd<uint32_t, MR>   sc0, sc1;  // the 8 scale bytes
    };
    static constexpr grouped_gemm_esimd::field QS = { 0, QK_K / 4, 2 }, QH = { QK_K / 4, QK_K / 32, 2 + QK_K / 4 },
                                               SC = { QK_K / 4 + QK_K / 32, QK_K / 32, 2 + QK_K / 4 + QK_K / 32 },
                                               D  = { QK_K / 4 + QK_K / 16, 2, 0 };
    static bool ok(const int K, const bool aos) { return K % qk == 0 && aos; }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace grouped_gemm_esimd;
        simd<uint16_t, MR> dh = s.u16(D, ib, 0);
        sb.d   = dh.template bit_cast_view<sycl::half>();
        sb.sc0 = s.template rows<1>(SC, ib, 0);
        sb.sc1 = s.template rows<1>(SC, ib, 4);
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        const int ib = kb / 8;
        r.q     = s.template rows<1>(QS, ib, 4 * j);
        r.signs = s.template rows<1>(QS, ib, QK_K / 8 + 4 * j);
        r.qh    = (s.template rows<1>(QH, ib, 4 * (j / 4)) >> (8 * (j % 4))) & 0xffu;
        simd<uint32_t, MR> sc = ((j < 4 ? sb.sc0 : sb.sc1) >> (8 * (j % 4))) & 0xffu;
        r.m0 = simd<sycl::half, MR>(simd<uint16_t, MR>(((sc & 0xfu) << 1) | 1u));
        r.m1 = simd<sycl::half, MR>(simd<uint16_t, MR>(((sc >> 4) << 1) | 1u));
        r.d  = sb.d;
    }

    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        constexpr int RC = GROUPED_GEMM_RC;
        // entry e of row: low byte e of q, bits 2e, 2e+1 of qh as bits 8, 9
        simd<uint32_t, RC * 4> qb  = r.q.template select<RC, 1>(g * RC).template bit_cast_view<uint8_t>();  // [row][e]
        simd<uint32_t, RC>     qhr = r.qh.template select<RC, 1>(g * RC);
        simd<uint32_t, RC * 4> qh  = qhr.template replicate_vs_w_hs<RC, 1, 4, 0>(0);
        simd<uint32_t, RC * 4> e(0, 1);
        e &= 3;
        simd<uint32_t, RC * 4> idx = qb | (((qh >> (2 * e)) & 3u) << 8);
        simd<uint32_t, RC * 4> sbt = r.signs.template select<RC, 1>(g * RC).template bit_cast_view<uint8_t>();  // [row][e]
        // lanes [h][row][e % 2][qword]
        simd<uint32_t, RC * 8> go, so;
        auto gv = go.template bit_cast_view<uint32_t, 2 * RC, 4>();
        auto sv = so.template bit_cast_view<uint32_t, 2 * RC, 4>();
        auto im = idx.template bit_cast_view<uint32_t, RC, 4>();
        auto sm = sbt.template bit_cast_view<uint32_t, RC, 4>();
#pragma unroll
        for (int ee = 0; ee < 4; ++ee) {
            simd<uint32_t, RC> gi = (simd<uint32_t, RC>(im.template select<RC, 1, 1, 1>(0, ee)) << 4) + (uint32_t) GRID;
            simd<uint32_t, RC> si = (simd<uint32_t, RC>(sm.template select<RC, 1, 1, 1>(0, ee)) << 4) + (uint32_t) SIGN;
            gv.template select<RC, 1, 1, 1>((ee / 2) * RC, (ee % 2) * 2)     = gi;
            gv.template select<RC, 1, 1, 1>((ee / 2) * RC, (ee % 2) * 2 + 1) = gi + 8u;
            sv.template select<RC, 1, 1, 1>((ee / 2) * RC, (ee % 2) * 2)     = si;
            sv.template select<RC, 1, 1, 1>((ee / 2) * RC, (ee % 2) * 2 + 1) = si + 8u;
        }
        simd<uint64_t, RC * 8> v  = slm_gather<uint64_t, RC * 8>(go);
        simd<uint64_t, RC * 8> sg = slm_gather<uint64_t, RC * 8>(so);
        v ^= sg;
        a_halves a = v.template bit_cast_view<sycl::half>();
        simd<sycl::half, RC> m0 = r.m0.template select<RC, 1>(g * RC);
        simd<sycl::half, RC> m1 = r.m1.template select<RC, 1>(g * RC);
        simd<sycl::half, RC> d  = r.d.template select<RC, 1>(g * RC);
#pragma unroll
        for (int i = 0; i < 2 * RC; ++i) {
            auto ai = a.template select<16, 1>(i * 16);
            ai      = ai * (i < RC ? m0[i % RC] : m1[i % RC]);
            ai      = ai * d[i % RC];
        }
        return a;
    }
};

// [a770] [d 2][qs 64] per 256 values, AoS only. Sub-block j (32 values): 4 grid indices (bytes 8j..8j+3) and an
// aux dword (8j + 4) with 4 x 7-bit sign indices and a 4-bit scale on top: d * (0.5 + s) * 0.25
template <int MR> struct grouped_gemm_esimd_a<block_iq2_xxs, MR> {
    static constexpr bool supported = true;
    static constexpr int  qk        = QK_K;
    static constexpr bool whole     = false;
    static constexpr int  slm_bytes = 256 * sizeof(uint16_t);
    static ESIMD_INLINE void init_slm() { iq2_grid_codes_to_slm<256>(iq2xxs_grid); }
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR> q;    // the 4 grid indices
        grouped_gemm_esimd::simd<uint32_t, MR> sg;   // the 32 sign bits
        grouped_gemm_esimd::simd<float, MR>    d;
    };
    struct sb_t {
        grouped_gemm_esimd::simd<float, MR> d;
    };
    static constexpr grouped_gemm_esimd::field QS = { 0, QK_K / 4, 2 }, D = { QK_K / 4, 2, 0 };
    static bool ok(const int K, const bool aos) { return K % qk == 0 && aos; }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace grouped_gemm_esimd;
        simd<uint16_t, MR> dh = s.u16(D, ib, 0);
        sb.d = simd<sycl::half, MR>(dh.template bit_cast_view<sycl::half>());
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        const int              ib  = kb / 8;
        simd<uint32_t, MR * 2> w   = s.template rows<2>(QS, ib, 8 * j);  // [row][grid, aux]
        simd<uint32_t, MR>     aux = w.template select<MR, 2>(1);
        r.q                        = w.template select<MR, 2>(0);
        r.d                        = sb.d * (0.5f + simd<float, MR>(aux >> 28)) * 0.25f;
        simd<uint32_t, MR> sg = 0;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            sg |= iq2_sign_byte<MR>((aux >> (7 * il)) & 127u) << (8 * il);
        }
        r.sg = sg;
    }
    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        constexpr int          RC  = GROUPED_GEMM_RC;
        simd<uint32_t, RC * 4> idx = r.q.template select<RC, 1>(g * RC).template bit_cast_view<uint8_t>();
        simd<float, RC>        d   = r.d.template select<RC, 1>(g * RC);
        return iq2_codes_signed(idx, r.sg.template select<RC, 1>(g * RC), d, d);
    }
};

// [a770] [d 2][qs 32 x u16][scales 8] per 256 values, AoS only. Sub-block j: 4 u16 at 2 + 8j, each a 9-bit grid
// index and a 7-bit sign index; d * (0.5 + nibble) * 0.25 with the low nibble of scales[j] for entries 0, 1 and
// the high one for 2, 3
template <int MR> struct grouped_gemm_esimd_a<block_iq2_xs, MR> {
    static constexpr bool supported = true;
    static constexpr int  qk        = QK_K;
    static constexpr bool whole     = false;
    static constexpr int  slm_bytes = 512 * sizeof(uint16_t);
    static ESIMD_INLINE void init_slm() { iq2_grid_codes_to_slm<512>(iq2xs_grid); }
    struct raw {
        grouped_gemm_esimd::simd<uint32_t, MR * 2> q;  // [row][2 dwords]: the 4 u16 entries
        grouped_gemm_esimd::simd<uint32_t, MR>     sg;
        grouped_gemm_esimd::simd<float, MR>        d0, d1;
    };
    struct sb_t {
        grouped_gemm_esimd::simd<float, MR>    d;
        grouped_gemm_esimd::simd<uint32_t, MR> sc0, sc1;
    };
    static constexpr grouped_gemm_esimd::field QS = { 0, QK_K / 4, 2 }, SC = { QK_K / 4, QK_K / 32, 2 + QK_K / 4 },
                                               D  = { QK_K / 4 + QK_K / 32, 2, 0 };
    static bool ok(const int K, const bool aos) { return K % qk == 0 && aos; }
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t & sb, const Sl & s, const int ib) {
        using namespace grouped_gemm_esimd;
        simd<uint16_t, MR> dh = s.u16(D, ib, 0);
        sb.d   = simd<sycl::half, MR>(dh.template bit_cast_view<sycl::half>());
        sb.sc0 = s.template rows<1>(SC, ib, 0);
        sb.sc1 = s.template rows<1>(SC, ib, 4);
    }
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t & sb, const Sl & s, const int kb, const int j) {
        using namespace grouped_gemm_esimd;
        const int ib = kb / 8;
        r.q          = s.template rows<2>(QS, ib, 8 * j);
        simd<uint32_t, MR> sc = ((j < 4 ? sb.sc0 : sb.sc1) >> (8 * (j % 4))) & 0xffu;
        r.d0 = sb.d * (0.5f + simd<float, MR>(sc & 0xfu)) * 0.25f;
        r.d1 = sb.d * (0.5f + simd<float, MR>(sc >> 4)) * 0.25f;
        simd<uint32_t, MR> w0 = r.q.template select<MR, 2>(0);
        simd<uint32_t, MR> w1 = r.q.template select<MR, 2>(1);
        r.sg = iq2_sign_byte<MR>((w0 >> 9) & 127u) | (iq2_sign_byte<MR>(w0 >> 25) << 8) |
               (iq2_sign_byte<MR>((w1 >> 9) & 127u) << 16) | (iq2_sign_byte<MR>(w1 >> 25) << 24);
    }
    template <int g> static ESIMD_INLINE grouped_gemm_esimd::a_halves decode(raw & r) {
        using namespace grouped_gemm_esimd;
        constexpr int          RC  = GROUPED_GEMM_RC;
        simd<uint32_t, RC * 4> e   = r.q.template select<RC * 2, 1>(g * RC * 2).template bit_cast_view<uint16_t>();
        return iq2_codes_signed(e & 511u, r.sg.template select<RC, 1>(g * RC), r.d0.template select<RC, 1>(g * RC),
                                r.d1.template select<RC, 1>(g * RC));
    }
};

// T is the dpas operand type, sycl::half or bfloat16: the type B is packed in. A is decoded in half
// either way and converted for bf16 (see the double rounding note at the conversion). AOS: the weight
// is in the canonical block layout rather than the reorder (SoA) one. A: the grouped_gemm_arch built for.
template <typename block_q_t, int KS, typename T, bool AOS, typename A> struct grouped_gemm_esimd_kernel {
    using F = grouped_gemm_esimd_a<block_q_t, A::MR>;

    const char *              src0_dd;
    size_t                    expert_stride;
    const ggml_sycl_grouped_gemm_tile * tiles;
    const T *                 packed;
    float *                   dst;
    int                       M;
    int                       Npad;
    int                       K;
    ggml_sycl_grouped_gemm_rows         dst_rows;
    bool                      tiled_b;  // [a770] B as [tile][k step][column tile][16 k pairs][NW] (no 2D loads only)

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (grouped_gemm_built<A>()) {
            run(it);
        }
    }

    ESIMD_INLINE void run(sycl::nd_item<1> it) const {
        using namespace sycl::ext::intel::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        constexpr int MR = A::MR;
        constexpr int NW = A::NW;
        constexpr int RC = GROUPED_GEMM_RC;
        constexpr int RG = MR / RC; // dpas row groups of this thread
        constexpr int BN = GGML_SYCL_GROUPED_GEMM_BN;
        constexpr int NT = BN / NW;

        if constexpr (F::slm_bytes > 0) {
            // the format's lookup table; a work-group is one thread, so nothing else writes it
            slm_init<F::slm_bytes>();
            gg_init_slm<F>((int) it.get_local_id(0), (int) it.get_local_range(0));
            if (it.get_local_range(0) > 1) {
                barrier();  // [a770] a work-group of several threads shares the table (each wrote all of it)
            }
        }

        const int mblocks = M / MR;
        const int gid     = it.get_global_id(0);
        const int t       = gid / mblocks;
        const int m0      = (gid % mblocks) * MR;

        const ggml_sycl_grouped_gemm_tile tile = tiles[t];
        if (tile.n1 <= tile.n0) {
            return;
        }
        const int b0 = t * BN; // the tile's packed-B columns

        // the slice of this expert
        const int             bpr = K / F::qk;
        const grouped_gemm_esimd::slice<MR, A::L2D> sl  = {
            (const uint8_t *) src0_dd + (size_t) tile.expert * expert_stride,
            M,
            bpr,
            M * bpr,
            m0,
            AOS,
            (int) sizeof(block_q_t)
        };
        const uint32_t *      bp  = (const uint32_t *) packed;
        const unsigned        bw  = (unsigned) Npad * 4; // bytes of one packed B row
        const int             nstep = K / GROUPED_GEMM_QK;

        simd<float, RC * NW> acc[RG][NT];
        simd<float, RC * NW> total[KS > 1 ? RG : 1][KS > 1 ? NT : 1];
#pragma unroll
        for (int g = 0; g < RG; ++g) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                acc[g][nt] = 0.0f;
                if constexpr (KS > 1) {
                    total[g][nt] = 0.0f;
                }
            }
        }

        // The tile's route map, gathered once up front; the K loop hides its latency, and the epilogue
        // below reads it at compile-time indices.
        const int          ncols = tile.n1 - tile.n0;
        simd_mask<BN>      cm    = simd<int32_t, BN>(0, 1) < ncols;
        simd<int32_t, BN>  i2 = 0, r1 = 0; // r1: the dst row slot, i1 % ne1
        if (dst_rows.map) {
            const int32_t *    mp = (const int32_t *) (dst_rows.map + tile.n0);
            simd<uint32_t, BN> mo(0, sizeof(mmid_row_mapping));
            simd<int32_t, BN>  i1 = gather<int32_t, BN>(mp, mo, cm);
            i2                    = gather<int32_t, BN>(mp + 1, mo, cm);
            // once per thread in 32 bits: a 64-bit modulo per column is emulated, and at 20 columns a
            // tile it cost more than the whole GEMM (7.2 vs 3.1 ms)
            r1 = i1 % simd<int32_t, BN>((int32_t) dst_rows.ne1);
        }

        // One k step at a time: the format's stored bits for the MR rows, and the 16 k pairs x NW
        // columns of packed B per dpas column tile, one 2D block message each (without 2D loads, one
        // block load per packed row, cut into the tiles in registers). A second stage in
        // flight spilled 7 KB of the 256 registers and ran 1.6x slower; the other threads of the
        // XVE hide the load latency instead.
        // A stored block's metadata (its sub-block scales) is loaded once per block. With KS > 1 the
        // K split of the joint_matrix kernel is reproduced for bit-identical output (a second set of
        // accumulators); KS == 1 sums the whole K in one, which is a different f32 rounding order and
        // frees the 4 KB of registers the second set holds.
        constexpr int    KPB       = F::qk / GROUPED_GEMM_QK;  // k steps per stored block
        int           split     = 0;
        int           split_end = KS > 1 ? nstep / KS : nstep;
        typename F::sb_t sb;
        for (int kb = 0; kb < nstep; ++kb) {
            const int j = kb % KPB;
            if (j == 0) {
                F::load_sb(sb, sl, kb / KPB);
            }
            typename F::raw r;
            F::load(r, sb, sl, kb, j);
            simd<uint32_t, 16 * NW> b[NT]; // [16 k pairs][NW columns] each
            if constexpr (A::L2D) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    b[nt] = load_2d<uint32_t, NW, 16>(bp, bw - 1, K / 2 - 1, bw - 1, b0 + nt * NW, kb * 16);
                }
            } else if (tiled_b) {
                // [a770] each dpas operand is 16 x NW contiguous dwords: one block load, no reshuffle (the row-wise
                // layout took 16 loads and 4 x 16 moves a k step)
                const uint32_t * bt = bp + ((size_t) t * nstep + kb) * (16 * BN);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    b[nt] = block_load<uint32_t, 16 * NW>(bt + nt * 16 * NW, overaligned_tag<16>{});
                }
            } else {
                simd<uint32_t, 16 * BN> bm;
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    bm.template select<BN, 1>(r * BN) =
                        block_load<uint32_t, BN>(bp + (size_t) (kb * 16 + r) * Npad + b0, overaligned_tag<16>{});
                }
                auto bv = bm.template bit_cast_view<uint32_t, 16, BN>();
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    b[nt] = bv.template select<16, 1, NW, 1>(0, nt * NW);
                }
            }
            simd<sycl::half, MR * GROUPED_GEMM_QK> all;
            if constexpr (F::whole) {
                all = F::decode_all(r);
            }
            // one row group of the thread, g a compile-time constant: with a runtime g the larger
            // decodes were left rolled
            auto row_group = [&](auto gc) SYCL_ESIMD_FUNCTION {
                constexpr int g = decltype(gc)::value;
                grouped_gemm_esimd::a_halves av;
                if constexpr (F::whole) {
                    // [row][32 k] of the whole tile to this row group's [k half][row][16 k]
                    auto am = all.template bit_cast_view<sycl::half, MR, GROUPED_GEMM_QK>();
                    av.template select<RC * 16, 1>(0)       = am.template select<RC, 1, 16, 1>(g * RC, 0);
                    av.template select<RC * 16, 1>(RC * 16) = am.template select<RC, 1, 16, 1>(g * RC, 16);
                } else {
                    av = F::template decode<g>(r);
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    // A of this k16 half: rows x k [16h, 16h+16), row major
                    simd<sycl::half, RC * 16> ah = av.template select<RC * 16, 1>(h * RC * 16);
                    simd<T, RC * 16>          at;
                    if constexpr (std::is_same_v<T, sycl::half>) {
                        at = ah;
                    } else {
                        // rounded twice (f32 to half in the decode, half to bf16 here), so A's rounding
                        // error is about twice the joint_matrix bf16 stage's, which rounds f32 once
                        at = simd<float, RC * 16>(ah);
                    }
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        simd<uint32_t, 8 * NW> bh32 = b[nt].template select<8 * NW, 1>(h * 8 * NW);
                        simd<T, 16 * NW>       bh   = bh32.template bit_cast_view<T>();
                        acc[g][nt] = xmx::dpas<8, RC, float, float>(acc[g][nt], bh, at);
                    }
                }
            };
            grouped_gemm_esimd::static_for<0, RG>::run(row_group);
            if constexpr (KS > 1) {
                // the K split's range ends, in k steps; a range's partial joins the total when it closes
                if (kb + 1 == split_end) {
#pragma unroll
                    for (int g = 0; g < RG; ++g) {
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) {
                            total[g][nt] += acc[g][nt];
                            acc[g][nt] = 0.0f;
                        }
                    }
                    ++split;
                    split_end = ((split + 1) * nstep) / KS;
                }
            }
        }
        (void) split;
        (void) split_end;

        // column c of the tile: MR consecutive floats of one dst row. Unrolled, so c indexes the
        // accumulators at compile time; a runtime index sends them all to private memory.
#pragma unroll
        for (int c = 0; c < BN; ++c) {
            if (c >= ncols) {
                continue;
            }
            simd<float, MR> col;
#pragma unroll
            for (int g = 0; g < RG; ++g) {
                if constexpr (KS > 1) {
                    col.template select<RC, 1>(g * RC) = total[g][c / NW].template select<RC, NW>(c % NW);
                } else {
                    col.template select<RC, 1>(g * RC) = acc[g][c / NW].template select<RC, NW>(c % NW);
                }
            }
            if constexpr (gg_out_scale<F>::v != 1.0f) {
                col *= gg_out_scale<F>::v;
            }
            const int n = tile.n0 + c;
            if (dst_rows.map) {
                float * out = (float *) (dst_rows.base + (size_t) r1[c] * dst_rows.nb1 + i2[c] * dst_rows.nb2) + m0;
                block_store<float, MR>(out, col, element_aligned_tag{});
            } else {
                block_store<float, MR>(dst + (size_t) n * M + m0, col, element_aligned_tag{});
            }
        }
    }

    auto get(syclexp::properties_tag) const { return syclexp::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// [a770] The tiled-B kernel with two schedule tiles a thread: the schedule pairs each expert's tiles (tile 2p and
// 2p + 1 are one expert's, the second possibly empty), so one decode of the A rows feeds 64 columns. The A side
// (row gathers, decode) is most of the instructions of a k step; it is now spent once per 64 columns instead of
// per 32. The k loop is instantiated for 64 and for 32 columns (an empty second tile) and has no branches inside
// a step, so the compiler can hoist the B loads and interleave the dpas chains.
#ifndef GG_PRE_B
#define GG_PRE_B 2
#endif
template <typename block_q_t, typename T, bool AOS, typename A, bool SITU = false> struct grouped_gemm_esimd_kernel2 {
    using F = grouped_gemm_esimd_a<block_q_t, A::MR>;

    const char *                        src0_dd;
    size_t                              expert_stride;
    const ggml_sycl_grouped_gemm_tile * tiles;
    const T *                           packed;
    int                                 M;
    int                                 K;
    ggml_sycl_grouped_gemm_rows         dst_rows;
    ggml_sycl_gg_situ                   situ;  // [a770] on: the SITU of the scaled gate and up rows, see below

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (grouped_gemm_built<A>() && !A::L2D) {
            run(it);
        }
    }

    static constexpr int MR = A::MR;
    static constexpr int NW = A::NW;
    static constexpr int RC = GROUPED_GEMM_RC;
    static constexpr int RG = MR / RC;
    static constexpr int BN = GGML_SYCL_GROUPED_GEMM_BN;
    static constexpr int NT = BN / NW;
    static constexpr int NQ = 2 * NT;  // dpas column tiles of the pair

    // SKIP: a uniform branch around each dpas column tile past the columns (nq0 / nq1 of them): the IQ2 decodes need
    // the registers the hoisted B loads of the branch-free loop take (it spilled 1 KB, 1.7x slower)
    template <int NQA, bool SKIP, typename Sl>
    ESIMD_INLINE void kloop(const Sl & sl, const int t, const int nq0, const int nq1,
                            sycl::ext::intel::esimd::simd<float, RC * NW> (&acc)[RG][NQ]) const {
        using namespace sycl::ext::intel::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        const uint32_t * bp    = (const uint32_t *) packed;
        const int        nstep = K / GROUPED_GEMM_QK;
        constexpr int    KPB   = F::qk / GROUPED_GEMM_QK;
        typename F::sb_t sb;
        for (int kb = 0; kb < nstep; ++kb) {
            typename F::raw r;
            if (kb % KPB == 0) {
                F::load_sb(sb, sl, kb / KPB);
            }
            F::load(r, sb, sl, kb, kb % KPB);
            const uint32_t * bt0 = bp + ((size_t) t * nstep + kb) * (16 * BN);
            const uint32_t * bt1 = bp + ((size_t) (t + 1) * nstep + kb) * (16 * BN);
            // the first PRE column tiles of B are loaded before the decode, so their latency overlaps it
            constexpr int PRE = SKIP ? 0 : GG_PRE_B;
            simd<uint32_t, 16 * NW> bpre[PRE > 0 ? PRE : 1];
#pragma unroll
            for (int q = 0; q < PRE; ++q) {
                bpre[q] = block_load<uint32_t, 16 * NW>(q < NT ? bt0 + q * 16 * NW : bt1 + (q - NT) * 16 * NW,
                                                        overaligned_tag<16>{});
            }

            grouped_gemm_esimd::a_halves av[RG];
            if constexpr (F::whole) {
                simd<sycl::half, MR * GROUPED_GEMM_QK> all = F::decode_all(r);
                auto am = all.template bit_cast_view<sycl::half, MR, GROUPED_GEMM_QK>();
#pragma unroll
                for (int g = 0; g < RG; ++g) {
                    av[g].template select<RC * 16, 1>(0)       = am.template select<RC, 1, 16, 1>(g * RC, 0);
                    av[g].template select<RC * 16, 1>(RC * 16) = am.template select<RC, 1, 16, 1>(g * RC, 16);
                }
            } else {
                auto dec = [&](auto gc) SYCL_ESIMD_FUNCTION {
                    constexpr int g = decltype(gc)::value;
                    av[g]           = F::template decode<g>(r);
                };
                grouped_gemm_esimd::static_for<0, RG>::run(dec);
            }
#pragma unroll
            for (int q = 0; q < NQA; ++q) {
                if constexpr (SKIP) {
                    if (!(q < NT ? q < nq0 : q - NT < nq1)) {
                        continue;
                    }
                }
                const uint32_t *        src = q < NT ? bt0 + q * 16 * NW : bt1 + (q - NT) * 16 * NW;
                simd<uint32_t, 16 * NW> b;
                if (q < PRE) {
                    b = bpre[q < PRE ? q : 0];
                } else {
                    b = block_load<uint32_t, 16 * NW>(src, overaligned_tag<16>{});
                }
#pragma unroll
                for (int g = 0; g < RG; ++g) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        simd<sycl::half, RC * 16> ah = av[g].template select<RC * 16, 1>(h * RC * 16);
                        simd<T, RC * 16>          at;
                        if constexpr (std::is_same_v<T, sycl::half>) {
                            at = ah;
                        } else {
                            at = simd<float, RC * 16>(ah);
                        }
                        simd<uint32_t, 8 * NW> bh32 = b.template select<8 * NW, 1>(h * 8 * NW);
                        simd<T, 16 * NW>       bh   = bh32.template bit_cast_view<T>();
                        acc[g][q] = xmx::dpas<8, RC, float, float>(acc[g][q], bh, at);
                    }
                }
            }
        }
    }

    ESIMD_INLINE void run(sycl::nd_item<1> it) const {
        using namespace sycl::ext::intel::esimd;

        if constexpr (F::slm_bytes > 0) {
            slm_init<F::slm_bytes>();
            gg_init_slm<F>((int) it.get_local_id(0), (int) it.get_local_range(0));
            if (it.get_local_range(0) > 1) {
                barrier();
            }
        }

        const int mblocks = M / MR;
        const int gid     = it.get_global_id(0);
        const int t       = (gid / mblocks) * 2;
        // [a770] SITU epilogue: rows m0..m0+7 of the gate half and the same rows of the up half (M / 2 further)
        const int m0      = SITU ? (gid % mblocks) * (MR / 2) : (gid % mblocks) * MR;

        const ggml_sycl_grouped_gemm_tile tile0 = tiles[t];
        const ggml_sycl_grouped_gemm_tile tile1 = tiles[t + 1];
        const int nc0 = tile0.n1 - tile0.n0;
        const int nc1 = tile1.n1 - tile1.n0;
        if (nc0 <= 0) {
            return;
        }

        const int bpr = K / F::qk;
        const grouped_gemm_esimd::slice<MR, A::L2D> sl = {
            (const uint8_t *) src0_dd + (size_t) tile0.expert * expert_stride, M, bpr, M * bpr, m0, AOS,
            (int) sizeof(block_q_t), SITU ? M / 2 - MR / 2 : 0
        };

        simd<float, RC * NW> acc[RG][NQ];
#pragma unroll
        for (int g = 0; g < RG; ++g) {
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                acc[g][q] = 0.0f;
            }
        }
        if constexpr (gg_kperm<block_q_t> && !std::is_same_v<block_q_t, block_nvfp4>) {
            kloop<NQ, true>(sl, t, (nc0 + NW - 1) / NW, (nc1 + NW - 1) / NW, acc);
        } else if (nc1 > 0) {
            kloop<NQ, false>(sl, t, NT, NT, acc);
        } else {
            kloop<NT, false>(sl, t, NT, 0, acc);
        }

        // epilogue: column c of the pair, MR consecutive floats of one dst row
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
            const ggml_sycl_grouped_gemm_tile tl = ti == 0 ? tile0 : tile1;
            const int                         nc = ti == 0 ? nc0 : nc1;
            if (nc <= 0) {
                continue;
            }
            simd_mask<BN>      cm = simd<int32_t, BN>(0, 1) < nc;
            const int32_t *    mp = (const int32_t *) (dst_rows.map + tl.n0);
            simd<uint32_t, BN> mo(0, sizeof(mmid_row_mapping));
            simd<int32_t, BN>  i1 = gather<int32_t, BN>(mp, mo, cm);
            simd<int32_t, BN>  i2 = gather<int32_t, BN>(mp + 1, mo, cm);
            simd<int32_t, BN>  r1 = i1 % simd<int32_t, BN>((int32_t) dst_rows.ne1);
            if constexpr (SITU) {
                // out = b tanh(g/ib') sigmoid(g) * l tanh(u/il'), g and u the gate and up values times the expert's
                // scale (ink-fuse.cpp, fusion 1), into the SITU node's [M/2, slot, token] rows
                const float es = situ.scale[tl.expert] * gg_out_scale<F>::v;
#pragma unroll
                for (int c = 0; c < BN; ++c) {
                    if (c >= nc) {
                        continue;
                    }
                    simd<float, RC> gv = acc[0][ti * NT + c / NW].template select<RC, NW>(c % NW);
                    simd<float, RC> uv = acc[1][ti * NT + c / NW].template select<RC, NW>(c % NW);
                    gv *= es;
                    uv *= es;
                    simd<float, RC> sg = 1.0f / (1.0f + exp(-gv));
                    simd<float, RC> tg = gv * situ.ib;
                    simd<float, RC> tu = uv * situ.il;
                    // tanh(x) = sign(x) (1 - e) / (1 + e), e = exp(-2|x|): no cancellation near 0
                    auto th = [](simd<float, RC> x) SYCL_ESIMD_FUNCTION {
                        simd<float, RC> e = exp(-2.0f * abs(x));
                        simd<float, RC> r = (1.0f - e) / (1.0f + e);
                        r.merge(-r, x < 0.0f);
                        return r;
                    };
                    tg = th(tg);
                    tu = th(tu);
                    simd<float, RC> o = (situ.b * tg) * sg * (situ.l * tu);
                    float * out = situ.out + (size_t) i2[c] * situ.o2 + (size_t) r1[c] * situ.o1 + m0;
                    block_store<float, RC>(out, o, element_aligned_tag{});
                }
                continue;
            }
#pragma unroll
            for (int c = 0; c < BN; ++c) {
                if (c >= nc) {
                    continue;
                }
                simd<float, MR> col;
#pragma unroll
                for (int g = 0; g < RG; ++g) {
                    col.template select<RC, 1>(g * RC) = acc[g][ti * NT + c / NW].template select<RC, NW>(c % NW);
                }
                if constexpr (gg_out_scale<F>::v != 1.0f) {
                    col *= gg_out_scale<F>::v;
                }
                float * out = (float *) (dst_rows.base + (size_t) r1[c] * dst_rows.nb1 + i2[c] * dst_rows.nb2) + m0;
                block_store<float, MR>(out, col, element_aligned_tag{});
            }
        }
    }

    auto get(syclexp::properties_tag) const { return syclexp::properties{ sycl::ext::intel::experimental::grf_size<256> }; }
};

// the weights' surfaces: 2D block loads (SoA with L2D) want 64-byte aligned bases, the dword gathers 4
static bool grouped_gemm_esimd_weights_ok(const char * w, const size_t expert_stride, const bool l2d) {
    const size_t a = l2d ? 64 : 4;
    return (uintptr_t) w % a == 0 && expert_stride % a == 0;
}

ggml_sycl_gg_situ g_ggml_sycl_gg_situ;
bool              g_ggml_sycl_gg_situ_used = false;

// 0 off, 1 on (default), 2 on with the joint_matrix kernel's K-split order reproduced (bit-identical output)
static int ggml_sycl_grouped_gemm_esimd_mode() {
    return g_ggml_sycl_mmid_esimd;
}

bool ggml_sycl_grouped_gemm_esimd_enabled() {
#if defined(GGML_SYCL_SUPPORT_XMX)
    return g_ggml_sycl_enable_esimd && ggml_sycl_grouped_gemm_esimd_mode() != 0;
#else
    return false;
#endif
}

template <typename block_q_t, typename T, bool AOS, typename A>
static void grouped_gemm_esimd_launch(const char *                        src0_dd,
                                      size_t                              expert_stride,
                                      const ggml_sycl_grouped_gemm_tile * tiles,
                                      const T *                           packed,
                                      float *                             dst,
                                      int                                 M,
                                      int                                 Npad,
                                      int                                 K,
                                      const ggml_sycl_grouped_gemm_rows & dst_rows,
                                      int64_t                             n_tiles,
                                      dpct::queue_ptr                     stream,
                                      int                                 tiled_b) {
    // [a770] GGML_SYCL_GG_WG threads a work-group (consecutive row blocks of one tile): the format's SLM table
    // is allocated once per work-group rather than once per thread
    static const int wg_env = getenv("GGML_SYCL_GG_WG") ? atoi(getenv("GGML_SYCL_GG_WG")) : 8;
    int              wg     = wg_env;
    while (wg > 1 && (M / A::MR) % wg != 0) {
        wg /= 2;
    }
    const sycl::nd_range<1> range((size_t) n_tiles * (M / A::MR), (size_t) wg);
    if constexpr (!A::L2D) {
        if (tiled_b == 2) {  // [a770] paired schedule: two tiles a thread
            const sycl::nd_range<1> r2((size_t) (n_tiles / 2) * (M / A::MR), (size_t) wg);
            ggml_sycl_gg_situ situ;
            if (g_ggml_sycl_gg_situ.on && M % (2 * A::MR) == 0 && A::MR == 16) {
                situ                       = g_ggml_sycl_gg_situ;
                g_ggml_sycl_gg_situ_used   = true;
            }
            if (situ.on) {
                stream->parallel_for(r2, grouped_gemm_esimd_kernel2<block_q_t, T, AOS, A, true>{
                                             src0_dd, expert_stride, tiles, packed, M, K, dst_rows, situ });
            } else {
                stream->parallel_for(r2, grouped_gemm_esimd_kernel2<block_q_t, T, AOS, A>{
                                             src0_dd, expert_stride, tiles, packed, M, K, dst_rows, situ });
            }
            return;
        }
    }
    if (ggml_sycl_grouped_gemm_esimd_mode() == 2) {
        stream->parallel_for(range, grouped_gemm_esimd_kernel<block_q_t, GGML_SYCL_GROUPED_GEMM_KSPLIT, T, AOS, A>{
                                        src0_dd, expert_stride, tiles, packed, dst, M, Npad, K, dst_rows, tiled_b != 0 });
    } else {
        stream->parallel_for(range, grouped_gemm_esimd_kernel<block_q_t, 1, T, AOS, A>{
                                        src0_dd, expert_stride, tiles, packed, dst, M, Npad, K, dst_rows, tiled_b != 0 });
    }
}

template <typename block_q_t, typename T, typename A>
static bool grouped_gemm_esimd_run(const char *                        src0_dd,
                                   size_t                              expert_stride,
                                   const ggml_sycl_grouped_gemm_tile * tiles,
                                   const T *                           packed,
                                   float *                             dst,
                                   int                                 M,
                                   int                                 Npad,
                                   int                                 K,
                                   const ggml_sycl_grouped_gemm_rows & dst_rows,
                                   bool                                reordered,
                                   int64_t                             n_tiles,
                                   dpct::queue_ptr                     stream,
                                   int                                 tiled_b) {
    using F = grouped_gemm_esimd_a<block_q_t, A::MR>;
    // whole row groups and stored blocks, every K-split range non-empty (also in mode 1, so both
    // modes take the same shapes); B is read with 2D block loads, which want 64-byte aligned
    // surfaces and pitches, or with 16-byte aligned block loads of whole tiles
    if (M % A::MR != 0 || !F::ok(K, !reordered) || K < GROUPED_GEMM_QK * GGML_SYCL_GROUPED_GEMM_KSPLIT ||
        !grouped_gemm_esimd_weights_ok(src0_dd, expert_stride, reordered && A::L2D) || ((uintptr_t) packed % 64) != 0 ||
        Npad % 16 != 0) {
        return false;
    }
    if ((tiled_b && A::L2D) || (gg_kperm<block_q_t> && !tiled_b) || (tiled_b == 2 && (!dst_rows.map || n_tiles % 2))) {
        return false;  // the tiled B is for the block-load path only; a permuted decode needs the permuted B
    }
    if (reordered) {
        grouped_gemm_esimd_launch<block_q_t, T, false, A>(src0_dd, expert_stride, tiles, packed, dst, M, Npad, K,
                                                          dst_rows, n_tiles, stream, tiled_b);
    } else {
        grouped_gemm_esimd_launch<block_q_t, T, true, A>(src0_dd, expert_stride, tiles, packed, dst, M, Npad, K,
                                                         dst_rows, n_tiles, stream, tiled_b);
    }
    return true;
}

// [a770] whether grouped_gemm_esimd_run takes these shapes on an arch without 2D loads (the tiled B layout)
template <typename block_q_t, typename A>
static bool grouped_gemm_esimd_accepts_arch(const char * src0_dd, size_t expert_stride, int M, int K, bool reordered,
                                            const void * packed, int Npad) {
    using F = grouped_gemm_esimd_a<block_q_t, A::MR>;
    return !A::L2D && M % A::MR == 0 && F::ok(K, !reordered) && K >= GROUPED_GEMM_QK * GGML_SYCL_GROUPED_GEMM_KSPLIT &&
           grouped_gemm_esimd_weights_ok(src0_dd, expert_stride, reordered && A::L2D) && ((uintptr_t) packed % 64) == 0 &&
           Npad % 16 == 0 && K % GROUPED_GEMM_QK == 0;
}

template <typename block_q_t, int NW>
int ggml_sycl_grouped_gemm_esimd_tiled_b(const char * src0_dd, size_t expert_stride, int M, int K, bool reordered,
                                         const void * packed, int Npad) {
    if constexpr (NW == 8 && grouped_gemm_built<grouped_gemm_xehpg>()) {
        static const bool on = !getenv("GGML_SYCL_GG_TILED_B") || atoi(getenv("GGML_SYCL_GG_TILED_B")) != 0;
        const bool ok = on && ggml_sycl_grouped_gemm_esimd_enabled() &&
               grouped_gemm_esimd_accepts_arch<block_q_t, grouped_gemm_xehpg>(src0_dd, expert_stride, M, K, reordered,
                                                                             packed, Npad);
        return ok ? (gg_kperm<block_q_t> ? 2 : 1) : 0;
    } else {
        return 0;
    }
}

template <typename block_q_t, typename T, int NW>
bool ggml_sycl_grouped_gemm_esimd(const char *                        src0_dd,
                                  size_t                              expert_stride,
                                  const ggml_sycl_grouped_gemm_tile * tiles,
                                  const T *                           packed,
                                  float *                             dst,
                                  int                                 M,
                                  int                                 Npad,
                                  int                                 K,
                                  const ggml_sycl_grouped_gemm_rows & dst_rows,
                                  bool                                reordered,
                                  int64_t                             n_tiles,
                                  dpct::queue_ptr                     stream,
                                  int                                 tiled_b) {
    static_assert(grouped_gemm_esimd_a<block_q_t>::supported == ggml_sycl_grouped_gemm_esimd_has<block_q_t>,
                  "the header's format list and the formats implemented here must agree");
    static_assert(NW == 8 || NW == 16, "the dpas widths of Xe-HPG and of Xe2 / Xe-HPC");
    if constexpr (NW == 16) {
        return grouped_gemm_esimd_run<block_q_t, T, grouped_gemm_xe2>(src0_dd, expert_stride, tiles, packed, dst, M,
                                                                      Npad, K, dst_rows, reordered, n_tiles, stream, tiled_b);
    } else {
        return grouped_gemm_esimd_run<block_q_t, T, grouped_gemm_xehpg>(src0_dd, expert_stride, tiles, packed, dst, M,
                                                                        Npad, K, dst_rows, reordered, n_tiles, stream, tiled_b);
    }
}

#define GROUPED_GEMM_ESIMD_INSTANCE_T(block_q_t, T, NW)                                               \
    template bool ggml_sycl_grouped_gemm_esimd<block_q_t, T, NW>(                                     \
        const char *, size_t, const ggml_sycl_grouped_gemm_tile *, const T *, float *, int, int, int, \
        const ggml_sycl_grouped_gemm_rows &, bool, int64_t, dpct::queue_ptr, int);
#define GROUPED_GEMM_ESIMD_INSTANCE(block_q_t)                                \
    template int ggml_sycl_grouped_gemm_esimd_tiled_b<block_q_t, 8>(const char *, size_t, int, int, bool, const void *, int); \
    template int ggml_sycl_grouped_gemm_esimd_tiled_b<block_q_t, 16>(const char *, size_t, int, int, bool, const void *, int); \
    GROUPED_GEMM_ESIMD_INSTANCE_T(block_q_t, sycl::half, 16)                  \
    GROUPED_GEMM_ESIMD_INSTANCE_T(block_q_t, sycl::ext::oneapi::bfloat16, 16) \
    GROUPED_GEMM_ESIMD_INSTANCE_T(block_q_t, sycl::half, 8)                   \
    GROUPED_GEMM_ESIMD_INSTANCE_T(block_q_t, sycl::ext::oneapi::bfloat16, 8)
GROUPED_GEMM_ESIMD_INSTANCE(block_q8_0)
GROUPED_GEMM_ESIMD_INSTANCE(block_iq4_nl)
GROUPED_GEMM_ESIMD_INSTANCE(block_iq4_xs)
GROUPED_GEMM_ESIMD_INSTANCE(block_iq3_s)
GROUPED_GEMM_ESIMD_INSTANCE(block_iq3_xxs)
GROUPED_GEMM_ESIMD_INSTANCE(block_q3_K)
GROUPED_GEMM_ESIMD_INSTANCE(block_q2_K)
GROUPED_GEMM_ESIMD_INSTANCE(block_q6_K)
GROUPED_GEMM_ESIMD_INSTANCE(block_q5_K)
GROUPED_GEMM_ESIMD_INSTANCE(block_q4_K)
GROUPED_GEMM_ESIMD_INSTANCE(block_nvfp4)
GROUPED_GEMM_ESIMD_INSTANCE(block_iq2_s)
GROUPED_GEMM_ESIMD_INSTANCE(block_iq2_xxs)
GROUPED_GEMM_ESIMD_INSTANCE(block_iq2_xs)
