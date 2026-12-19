// tools/accord-worker/acrd_expert_transcode.hpp
//
// MIT License.
// Load-time weight transcoding for Qualcomm Hexagon HTP Expert Worker
// (--hexagon-transcode off|low-bloat|lossless|approx, env ACCORD_HEXAGON_TRANSCODE).
//
// Translates IQ-family wire formats that ggml-hexagon does not natively execute
// in MUL_MAT_ID into Hexagon-native storage formats on the fly during LOAD and
// ep-cache restore, while keeping wire payloads and ep-cache entries untouched.
// Note: IQ4_XS (23) is natively supported by ggml-hexagon (upstream PR #34280,
// base 5dbb1917+) and is never transcoded.
//
//   LowBloat (expansion ratio <= 1.15x only; kept for backward CLI compatibility):
//     Currently 0 transcoded formats because IQ4_XS is native.
//     (Excludes IQ3_S 1.31x, IQ3_XXS 1.47x/2.14x, IQ2_S 2.56x so multi-worker
//      hosts place those layers on 1.00x workers instead.)
//
//   Lossless (default):
//     IQ3_S   (21) -> Q4_K   (12)  exact odd values +/-{1..15}           (1.31x)
//     IQ3_XXS (18) -> Q6_K   (14)  exact half-grid +/-{2..31}            (2.14x)
//
//   Approx:
//     IQ3_S   (21) -> Q4_K   (12)  exact                                 (1.31x)
//     IQ3_XXS (18) -> Q4_K   (12)  14/16 exact, +/-62 -> +/-60 (3.2%)    (1.47x)
//     IQ2_S   (22) -> Q6_K   (14)  +/-{8,25,43} -> +/-{5,16,27}          (2.56x)
//
// Define ACCORD_EXPERT_TRANSCODE_POLICY_ONLY before including this header to use
// only the ggml-free mode parsing, expansion ratio, and format-advertisement policy.
// Portable C++17 using only public `ggml.h` APIs.
#pragma once

#if !defined(ACCORD_EXPERT_TRANSCODE_POLICY_ONLY)
#include "ggml.h"
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace accord_expert_transcode {

enum class HexagonTranscodeMode : uint8_t {
    Off      = 0,
    Lossless = 1,
    Approx   = 2,
    LowBloat = 3,
};

inline constexpr double kHexagonLowBloatMaxExpansion = 1.15;

// Wire-stable GGML type IDs (verified via static_assert against ggml.h when included).
inline constexpr uint32_t kGgmlTypeF32     = 0u;
inline constexpr uint32_t kGgmlTypeF16     = 1u;
inline constexpr uint32_t kGgmlTypeQ4_0    = 2u;
inline constexpr uint32_t kGgmlTypeQ8_0    = 8u;
inline constexpr uint32_t kGgmlTypeQ4_K    = 12u;
inline constexpr uint32_t kGgmlTypeQ5_K    = 13u;
inline constexpr uint32_t kGgmlTypeQ6_K    = 14u;
inline constexpr uint32_t kGgmlTypeIQ3_XXS = 18u;
inline constexpr uint32_t kGgmlTypeIQ4_NL  = 20u;
inline constexpr uint32_t kGgmlTypeIQ3_S   = 21u;
inline constexpr uint32_t kGgmlTypeIQ2_S   = 22u;
inline constexpr uint32_t kGgmlTypeIQ4_XS  = 23u;
inline constexpr uint32_t kGgmlTypeMXFP4   = 39u;

// Exact 256-element super-block byte sizes used to compute storage expansion ratios.
inline constexpr size_t kSuperBlockBytesQ4K     = 144u;
inline constexpr size_t kSuperBlockBytesQ6K     = 210u;
inline constexpr size_t kSuperBlockBytesIQ3XXS  = 98u;
inline constexpr size_t kSuperBlockBytesIQ3S    = 110u;
inline constexpr size_t kSuperBlockBytesIQ2S    = 82u;

inline const char* hexagon_transcode_mode_name(HexagonTranscodeMode mode) noexcept {
    switch (mode) {
    case HexagonTranscodeMode::Off:      return "off";
    case HexagonTranscodeMode::Lossless: return "lossless";
    case HexagonTranscodeMode::Approx:   return "approx";
    case HexagonTranscodeMode::LowBloat: return "low-bloat";
    default:                             return "unknown";
    }
}

inline HexagonTranscodeMode parse_hexagon_transcode_mode(const std::string& raw) {
    size_t b = 0;
    while (b < raw.size() && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
    size_t e = raw.size();
    while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
    std::string norm;
    norm.reserve(e - b);
    for (size_t i = b; i < e; ++i) {
        norm.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i]))));
    }
    if (norm == "off")                           return HexagonTranscodeMode::Off;
    if (norm == "low-bloat" || norm == "low_bloat") return HexagonTranscodeMode::LowBloat;
    if (norm == "lossless")                      return HexagonTranscodeMode::Lossless;
    if (norm == "approx")                        return HexagonTranscodeMode::Approx;
    throw std::runtime_error(
        "invalid --hexagon-transcode mode '" + raw + "' (expected: off, low-bloat, lossless, approx)");
}

inline HexagonTranscodeMode resolve_hexagon_transcode_from_cli_or_env(
    bool has_cli_override,
    HexagonTranscodeMode cli_mode,
    const char* env_value) {
    if (has_cli_override) {
        return cli_mode;
    }
    if (env_value != nullptr && *env_value != '\0') {
        return parse_hexagon_transcode_mode(env_value);
    }
    return HexagonTranscodeMode::Lossless;
}

inline HexagonTranscodeMode parse_hexagon_transcode_cli_and_env(
    int argc,
    const char* const* argv,
    const char* env_value) {
    bool has_cli = false;
    HexagonTranscodeMode cli_mode = HexagonTranscodeMode::Lossless;
    for (int i = 1; i < argc; ++i) {
        if (!argv || !argv[i]) continue;
        const std::string arg = argv[i];
        if (arg == "--") {
            break;
        }
        if (arg == "--hexagon-transcode") {
            if (i + 1 >= argc || argv[i + 1] == nullptr) {
                throw std::runtime_error("missing value for --hexagon-transcode");
            }
            cli_mode = parse_hexagon_transcode_mode(argv[++i]);
            has_cli = true;
            continue;
        }
        if (arg.rfind("--hexagon-transcode=", 0) == 0) {
            cli_mode = parse_hexagon_transcode_mode(arg.substr(20));
            has_cli = true;
            continue;
        }
    }
    return resolve_hexagon_transcode_from_cli_or_env(has_cli, cli_mode, env_value);
}

// Returns the exact storage/wire byte expansion ratio for a supported transcode pair,
// 1.0 for identity (no transcode), or 0.0 if the pair is unsupported.
inline double hexagon_transcode_expansion_ratio(
    uint32_t wire_type_id,
    uint32_t storage_type_id) noexcept {
    if (wire_type_id == storage_type_id) {
        return 1.0;
    }
    if (wire_type_id == kGgmlTypeIQ3_S && storage_type_id == kGgmlTypeQ4_K) {
        return static_cast<double>(kSuperBlockBytesQ4K) / static_cast<double>(kSuperBlockBytesIQ3S);
    }
    if (wire_type_id == kGgmlTypeIQ3_XXS && storage_type_id == kGgmlTypeQ6_K) {
        return static_cast<double>(kSuperBlockBytesQ6K) / static_cast<double>(kSuperBlockBytesIQ3XXS);
    }
    if (wire_type_id == kGgmlTypeIQ3_XXS && storage_type_id == kGgmlTypeQ4_K) {
        return static_cast<double>(kSuperBlockBytesQ4K) / static_cast<double>(kSuperBlockBytesIQ3XXS);
    }
    if (wire_type_id == kGgmlTypeIQ2_S && storage_type_id == kGgmlTypeQ6_K) {
        return static_cast<double>(kSuperBlockBytesQ6K) / static_cast<double>(kSuperBlockBytesIQ2S);
    }
    return 0.0;
}

inline uint32_t resolve_hexagon_storage_type_id(
    uint32_t wire_type_id,
    HexagonTranscodeMode mode) noexcept {
    if (mode == HexagonTranscodeMode::Off) {
        return wire_type_id;
    }
    if (mode == HexagonTranscodeMode::LowBloat) {
        const uint32_t candidate = resolve_hexagon_storage_type_id(wire_type_id, HexagonTranscodeMode::Lossless);
        if (candidate != wire_type_id) {
            const double ratio = hexagon_transcode_expansion_ratio(wire_type_id, candidate);
            if (ratio > 0.0 && ratio <= kHexagonLowBloatMaxExpansion) {
                return candidate;
            }
        }
        return wire_type_id;
    }
    switch (wire_type_id) {
    case kGgmlTypeIQ3_S:
        return kGgmlTypeQ4_K;
    case kGgmlTypeIQ3_XXS:
        return (mode == HexagonTranscodeMode::Approx) ? kGgmlTypeQ4_K : kGgmlTypeQ6_K;
    case kGgmlTypeIQ2_S:
        return (mode == HexagonTranscodeMode::Approx) ? kGgmlTypeQ6_K : wire_type_id;
    default:
        return wire_type_id;
    }
}

inline std::vector<uint32_t> build_hexagon_advertised_format_ids(
    const std::vector<uint32_t>& native_format_ids,
    HexagonTranscodeMode mode,
    bool transcode_active = true,
    size_t max_formats = 64u) {
    std::vector<uint32_t> native_sorted = native_format_ids;
    std::sort(native_sorted.begin(), native_sorted.end());
    native_sorted.erase(std::unique(native_sorted.begin(), native_sorted.end()), native_sorted.end());

    std::vector<uint32_t> out;
    out.reserve(std::min<size_t>(max_formats, native_sorted.size() + 3u));
    for (uint32_t id : native_sorted) {
        if (out.size() >= max_formats) break;
        out.push_back(id);
    }

    auto has_native = [&](uint32_t id) noexcept -> bool {
        return std::binary_search(native_sorted.begin(), native_sorted.end(), id);
    };

    if (transcode_active && mode != HexagonTranscodeMode::Off) {
        constexpr std::array<uint32_t, 3> kTranscodeWireCandidates = {
            kGgmlTypeIQ3_XXS,
            kGgmlTypeIQ3_S,
            kGgmlTypeIQ2_S,
        };
        for (uint32_t wire_id : kTranscodeWireCandidates) {
            if (out.size() >= max_formats) break;
            if (has_native(wire_id)) continue;
            const uint32_t storage_id = resolve_hexagon_storage_type_id(wire_id, mode);
            if (storage_id != wire_id && has_native(storage_id)) {
                out.push_back(wire_id);
            }
        }
    }

    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

#if !defined(ACCORD_EXPERT_TRANSCODE_POLICY_ONLY)

static_assert(kGgmlTypeF32     == static_cast<uint32_t>(GGML_TYPE_F32),     "kGgmlTypeF32 mismatch");
static_assert(kGgmlTypeF16     == static_cast<uint32_t>(GGML_TYPE_F16),     "kGgmlTypeF16 mismatch");
static_assert(kGgmlTypeQ4_0    == static_cast<uint32_t>(GGML_TYPE_Q4_0),    "kGgmlTypeQ4_0 mismatch");
static_assert(kGgmlTypeQ8_0    == static_cast<uint32_t>(GGML_TYPE_Q8_0),    "kGgmlTypeQ8_0 mismatch");
static_assert(kGgmlTypeQ4_K    == static_cast<uint32_t>(GGML_TYPE_Q4_K),    "kGgmlTypeQ4_K mismatch");
static_assert(kGgmlTypeQ5_K    == static_cast<uint32_t>(GGML_TYPE_Q5_K),    "kGgmlTypeQ5_K mismatch");
static_assert(kGgmlTypeQ6_K    == static_cast<uint32_t>(GGML_TYPE_Q6_K),    "kGgmlTypeQ6_K mismatch");
static_assert(kGgmlTypeIQ3_XXS == static_cast<uint32_t>(GGML_TYPE_IQ3_XXS), "kGgmlTypeIQ3_XXS mismatch");
static_assert(kGgmlTypeIQ4_NL  == static_cast<uint32_t>(GGML_TYPE_IQ4_NL),  "kGgmlTypeIQ4_NL mismatch");
static_assert(kGgmlTypeIQ3_S   == static_cast<uint32_t>(GGML_TYPE_IQ3_S),   "kGgmlTypeIQ3_S mismatch");
static_assert(kGgmlTypeIQ2_S   == static_cast<uint32_t>(GGML_TYPE_IQ2_S),   "kGgmlTypeIQ2_S mismatch");
static_assert(kGgmlTypeIQ4_XS  == static_cast<uint32_t>(GGML_TYPE_IQ4_XS),  "kGgmlTypeIQ4_XS mismatch");
static_assert(kGgmlTypeMXFP4   == static_cast<uint32_t>(GGML_TYPE_MXFP4),   "kGgmlTypeMXFP4 mismatch");

inline ggml_type resolve_hexagon_storage_type(ggml_type wire_type, HexagonTranscodeMode mode) noexcept {
    return static_cast<ggml_type>(
        resolve_hexagon_storage_type_id(static_cast<uint32_t>(wire_type), mode));
}

namespace detail {

constexpr size_t kQKK       = 256u;
constexpr size_t kScaleSize = 12u;

// Binary-compatible GGML block layouts (verified via static_assert + verify_ggml_block_layouts).
struct BlockQ4K {
    ggml_fp16_t d;
    ggml_fp16_t dmin;
    uint8_t     scales[kScaleSize];
    uint8_t     qs[kQKK / 2u];
};
static_assert(sizeof(BlockQ4K) == kSuperBlockBytesQ4K, "BlockQ4K size mismatch");

struct BlockQ6K {
    uint8_t     ql[kQKK / 2u];
    uint8_t     qh[kQKK / 4u];
    int8_t      scales[kQKK / 16u];
    ggml_fp16_t d;
};
static_assert(sizeof(BlockQ6K) == kSuperBlockBytesQ6K, "BlockQ6K size mismatch");

struct BlockIQ3XXS {
    ggml_fp16_t d;
    uint8_t     qs[3u * kQKK / 8u];
};
static_assert(sizeof(BlockIQ3XXS) == kSuperBlockBytesIQ3XXS, "BlockIQ3XXS size mismatch");

struct BlockIQ3S {
    ggml_fp16_t d;
    uint8_t     qs[kQKK / 4u];
    uint8_t     qh[kQKK / 32u];
    uint8_t     signs[kQKK / 8u];
    uint8_t     scales[kQKK / 64u];
};
static_assert(sizeof(BlockIQ3S) == kSuperBlockBytesIQ3S, "BlockIQ3S size mismatch");

struct BlockIQ2S {
    ggml_fp16_t d;
    uint8_t     qs[kQKK / 4u];
    uint8_t     qh[kQKK / 32u];
    uint8_t     scales[kQKK / 32u];
};
static_assert(sizeof(BlockIQ2S) == kSuperBlockBytesIQ2S, "BlockIQ2S size mismatch");

inline ggml_fp16_t safe_fp32_to_fp16(float v) noexcept {
    constexpr float kFp16Max = 65504.0f;
    if (!std::isfinite(v)) {
        if (std::isnan(v)) {
            return ggml_fp32_to_fp16(0.0f);
        }
        v = std::signbit(v) ? -kFp16Max : kFp16Max;
    } else if (v > kFp16Max) {
        v = kFp16Max;
    } else if (v < -kFp16Max) {
        v = -kFp16Max;
    }
    return ggml_fp32_to_fp16(v);
}

inline float safe_fp16_to_fp32(ggml_fp16_t h) noexcept {
    const float v = ggml_fp16_to_fp32(h);
    return std::isfinite(v) ? v : 0.0f;
}

inline void pack_q4_k_scales_and_qs(
    BlockQ4K& dst,
    const uint8_t ls[8],
    const uint8_t lm[8],
    const uint8_t q[kQKK]) noexcept {
    std::memset(dst.scales, 0, sizeof(dst.scales));
    for (int j = 0; j < 4; ++j) {
        dst.scales[j]     = static_cast<uint8_t>(ls[j] & 63u);
        dst.scales[j + 4] = static_cast<uint8_t>(lm[j] & 63u);
    }
    for (int j = 4; j < 8; ++j) {
        dst.scales[j + 4] = static_cast<uint8_t>((ls[j] & 0x0Fu) | ((lm[j] & 0x0Fu) << 4));
        dst.scales[j - 4] |= static_cast<uint8_t>(((ls[j] >> 4) & 3u) << 6);
        dst.scales[j]     |= static_cast<uint8_t>(((lm[j] >> 4) & 3u) << 6);
    }
    for (int g = 0; g < 4; ++g) {
        const int base = g * 64;
        uint8_t* out_q = dst.qs + g * 32;
        for (int l = 0; l < 32; ++l) {
            out_q[l] = static_cast<uint8_t>((q[base + l] & 0x0Fu) | ((q[base + 32 + l] & 0x0Fu) << 4));
        }
    }
}

inline void pack_q6_k_qs(BlockQ6K& dst, const int8_t q[kQKK]) noexcept {
    for (int h = 0; h < 2; ++h) {
        const int base = h * 128;
        uint8_t* ql = dst.ql + h * 64;
        uint8_t* qh = dst.qh + h * 32;
        for (int l = 0; l < 32; ++l) {
            const uint8_t u1 = static_cast<uint8_t>(q[base + l +  0] + 32);
            const uint8_t u2 = static_cast<uint8_t>(q[base + l + 32] + 32);
            const uint8_t u3 = static_cast<uint8_t>(q[base + l + 64] + 32);
            const uint8_t u4 = static_cast<uint8_t>(q[base + l + 96] + 32);
            ql[l +  0] = static_cast<uint8_t>((u1 & 0x0Fu) | ((u3 & 0x0Fu) << 4));
            ql[l + 32] = static_cast<uint8_t>((u2 & 0x0Fu) | ((u4 & 0x0Fu) << 4));
            qh[l]      = static_cast<uint8_t>(
                ((u1 >> 4) & 3u) |
                (((u2 >> 4) & 3u) << 2) |
                (((u3 >> 4) & 3u) << 4) |
                (((u4 >> 4) & 3u) << 6));
        }
    }
}

// Standard MIT GGML IQ-quantization codebooks (from ggml/src/ggml-common.h).
inline constexpr uint8_t kSignsIQ2XS[128] = {
      0u, 129u, 130u,   3u, 132u,   5u,   6u, 135u, 136u,   9u,  10u, 139u,  12u, 141u, 142u,  15u,
    144u,  17u,  18u, 147u,  20u, 149u, 150u,  23u,  24u, 153u, 154u,  27u, 156u,  29u,  30u, 159u,
    160u,  33u,  34u, 163u,  36u, 165u, 166u,  39u,  40u, 169u, 170u,  43u, 172u,  45u,  46u, 175u,
     48u, 177u, 178u,  51u, 180u,  53u,  54u, 183u, 184u,  57u,  58u, 187u,  60u, 189u, 190u,  63u,
    192u,  65u,  66u, 195u,  68u, 197u, 198u,  71u,  72u, 201u, 202u,  75u, 204u,  77u,  78u, 207u,
     80u, 209u, 210u,  83u, 212u,  85u,  86u, 215u, 216u,  89u,  90u, 219u,  92u, 221u, 222u,  95u,
     96u, 225u, 226u,  99u, 228u, 101u, 102u, 231u, 232u, 105u, 106u, 235u, 108u, 237u, 238u, 111u,
    240u, 113u, 114u, 243u, 116u, 245u, 246u, 119u, 120u, 249u, 250u, 123u, 252u, 125u, 126u, 255u,
};

inline constexpr uint32_t kIQ3XXSGrid[256] = {
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u,
};

inline constexpr uint32_t kIQ3SGrid[512] = {
    0x01010101u, 0x01010103u, 0x01010105u, 0x0101010bu, 0x0101010fu, 0x01010301u, 0x01010303u, 0x01010305u,
    0x01010309u, 0x0101030du, 0x01010501u, 0x01010503u, 0x0101050bu, 0x01010707u, 0x01010901u, 0x01010905u,
    0x0101090bu, 0x0101090fu, 0x01010b03u, 0x01010b07u, 0x01010d01u, 0x01010d05u, 0x01010f03u, 0x01010f09u,
    0x01010f0fu, 0x01030101u, 0x01030103u, 0x01030105u, 0x01030109u, 0x01030301u, 0x01030303u, 0x0103030bu,
    0x01030501u, 0x01030507u, 0x0103050fu, 0x01030703u, 0x0103070bu, 0x01030909u, 0x01030d03u, 0x01030d0bu,
    0x01030f05u, 0x01050101u, 0x01050103u, 0x0105010bu, 0x0105010fu, 0x01050301u, 0x01050307u, 0x0105030du,
    0x01050503u, 0x0105050bu, 0x01050701u, 0x01050709u, 0x01050905u, 0x0105090bu, 0x0105090fu, 0x01050b03u,
    0x01050b07u, 0x01050f01u, 0x01050f07u, 0x01070107u, 0x01070303u, 0x0107030bu, 0x01070501u, 0x01070505u,
    0x01070703u, 0x01070707u, 0x0107070du, 0x01070909u, 0x01070b01u, 0x01070b05u, 0x01070d0fu, 0x01070f03u,
    0x01070f0bu, 0x01090101u, 0x01090307u, 0x0109030fu, 0x01090503u, 0x01090509u, 0x01090705u, 0x01090901u,
    0x01090907u, 0x01090b03u, 0x01090f01u, 0x010b0105u, 0x010b0109u, 0x010b0501u, 0x010b0505u, 0x010b050du,
    0x010b0707u, 0x010b0903u, 0x010b090bu, 0x010b090fu, 0x010b0d0du, 0x010b0f07u, 0x010d010du, 0x010d0303u,
    0x010d0307u, 0x010d0703u, 0x010d0b05u, 0x010d0f03u, 0x010f0101u, 0x010f0105u, 0x010f0109u, 0x010f0501u,
    0x010f0505u, 0x010f050du, 0x010f0707u, 0x010f0b01u, 0x010f0b09u, 0x03010101u, 0x03010103u, 0x03010105u,
    0x03010109u, 0x03010301u, 0x03010303u, 0x03010307u, 0x0301030bu, 0x0301030fu, 0x03010501u, 0x03010505u,
    0x03010703u, 0x03010709u, 0x0301070du, 0x03010b09u, 0x03010b0du, 0x03010d03u, 0x03010f05u, 0x03030101u,
    0x03030103u, 0x03030107u, 0x0303010du, 0x03030301u, 0x03030309u, 0x03030503u, 0x03030701u, 0x03030707u,
    0x03030903u, 0x03030b01u, 0x03030b05u, 0x03030f01u, 0x03030f0du, 0x03050101u, 0x03050305u, 0x0305030bu,
    0x0305030fu, 0x03050501u, 0x03050509u, 0x03050705u, 0x03050901u, 0x03050907u, 0x03050b0bu, 0x03050d01u,
    0x03050f05u, 0x03070103u, 0x03070109u, 0x0307010fu, 0x03070301u, 0x03070307u, 0x03070503u, 0x0307050fu,
    0x03070701u, 0x03070709u, 0x03070903u, 0x03070d05u, 0x03070f01u, 0x03090107u, 0x0309010bu, 0x03090305u,
    0x03090309u, 0x03090703u, 0x03090707u, 0x03090905u, 0x0309090du, 0x03090b01u, 0x03090b09u, 0x030b0103u,
    0x030b0301u, 0x030b0307u, 0x030b0503u, 0x030b0701u, 0x030b0705u, 0x030b0b03u, 0x030d0501u, 0x030d0509u,
    0x030d050fu, 0x030d0909u, 0x030d090du, 0x030f0103u, 0x030f0107u, 0x030f0301u, 0x030f0305u, 0x030f0503u,
    0x030f070bu, 0x030f0903u, 0x030f0d05u, 0x030f0f01u, 0x05010101u, 0x05010103u, 0x05010107u, 0x0501010bu,
    0x0501010fu, 0x05010301u, 0x05010305u, 0x05010309u, 0x0501030du, 0x05010503u, 0x05010507u, 0x0501050fu,
    0x05010701u, 0x05010705u, 0x05010903u, 0x05010907u, 0x0501090bu, 0x05010b01u, 0x05010b05u, 0x05010d0fu,
    0x05010f01u, 0x05010f07u, 0x05010f0bu, 0x05030101u, 0x05030105u, 0x05030301u, 0x05030307u, 0x0503030fu,
    0x05030505u, 0x0503050bu, 0x05030703u, 0x05030709u, 0x05030905u, 0x05030b03u, 0x05050103u, 0x05050109u,
    0x0505010fu, 0x05050503u, 0x05050507u, 0x05050701u, 0x0505070fu, 0x05050903u, 0x05050b07u, 0x05050b0fu,
    0x05050f03u, 0x05050f09u, 0x05070101u, 0x05070105u, 0x0507010bu, 0x05070303u, 0x05070505u, 0x05070509u,
    0x05070703u, 0x05070707u, 0x05070905u, 0x05070b01u, 0x05070d0du, 0x05090103u, 0x0509010fu, 0x05090501u,
    0x05090507u, 0x05090705u, 0x0509070bu, 0x05090903u, 0x05090f05u, 0x05090f0bu, 0x050b0109u, 0x050b0303u,
    0x050b0505u, 0x050b070fu, 0x050b0901u, 0x050b0b07u, 0x050b0f01u, 0x050d0101u, 0x050d0105u, 0x050d010fu,
    0x050d0503u, 0x050d0b0bu, 0x050d0d03u, 0x050f010bu, 0x050f0303u, 0x050f050du, 0x050f0701u, 0x050f0907u,
    0x050f0b01u, 0x07010105u, 0x07010303u, 0x07010307u, 0x0701030bu, 0x0701030fu, 0x07010505u, 0x07010703u,
    0x07010707u, 0x0701070bu, 0x07010905u, 0x07010909u, 0x0701090fu, 0x07010b03u, 0x07010d07u, 0x07010f03u,
    0x07030103u, 0x07030107u, 0x0703010bu, 0x07030309u, 0x07030503u, 0x07030507u, 0x07030901u, 0x07030d01u,
    0x07030f05u, 0x07030f0du, 0x07050101u, 0x07050305u, 0x07050501u, 0x07050705u, 0x07050709u, 0x07050b01u,
    0x07070103u, 0x07070301u, 0x07070309u, 0x07070503u, 0x07070507u, 0x0707050fu, 0x07070701u, 0x07070903u,
    0x07070907u, 0x0707090fu, 0x07070b0bu, 0x07070f07u, 0x07090107u, 0x07090303u, 0x0709030du, 0x07090505u,
    0x07090703u, 0x07090b05u, 0x07090d01u, 0x07090d09u, 0x070b0103u, 0x070b0301u, 0x070b0305u, 0x070b050bu,
    0x070b0705u, 0x070b0909u, 0x070b0b0du, 0x070b0f07u, 0x070d030du, 0x070d0903u, 0x070f0103u, 0x070f0107u,
    0x070f0501u, 0x070f0505u, 0x070f070bu, 0x09010101u, 0x09010109u, 0x09010305u, 0x09010501u, 0x09010509u,
    0x0901050fu, 0x09010705u, 0x09010903u, 0x09010b01u, 0x09010f01u, 0x09030105u, 0x0903010fu, 0x09030303u,
    0x09030307u, 0x09030505u, 0x09030701u, 0x0903070bu, 0x09030907u, 0x09030b03u, 0x09030b0bu, 0x09050103u,
    0x09050107u, 0x09050301u, 0x0905030bu, 0x09050503u, 0x09050707u, 0x09050901u, 0x09050b0fu, 0x09050d05u,
    0x09050f01u, 0x09070109u, 0x09070303u, 0x09070307u, 0x09070501u, 0x09070505u, 0x09070703u, 0x0907070bu,
    0x09090101u, 0x09090105u, 0x09090509u, 0x0909070fu, 0x09090901u, 0x09090f03u, 0x090b010bu, 0x090b010fu,
    0x090b0503u, 0x090b0d05u, 0x090d0307u, 0x090d0709u, 0x090d0d01u, 0x090f0301u, 0x090f030bu, 0x090f0701u,
    0x090f0907u, 0x090f0b03u, 0x0b010105u, 0x0b010301u, 0x0b010309u, 0x0b010505u, 0x0b010901u, 0x0b010909u,
    0x0b01090fu, 0x0b010b05u, 0x0b010d0du, 0x0b010f09u, 0x0b030103u, 0x0b030107u, 0x0b03010bu, 0x0b030305u,
    0x0b030503u, 0x0b030705u, 0x0b030f05u, 0x0b050101u, 0x0b050303u, 0x0b050507u, 0x0b050701u, 0x0b05070du,
    0x0b050b07u, 0x0b070105u, 0x0b07010fu, 0x0b070301u, 0x0b07050fu, 0x0b070909u, 0x0b070b03u, 0x0b070d0bu,
    0x0b070f07u, 0x0b090103u, 0x0b090109u, 0x0b090501u, 0x0b090705u, 0x0b09090du, 0x0b0b0305u, 0x0b0b050du,
    0x0b0b0b03u, 0x0b0b0b07u, 0x0b0d0905u, 0x0b0f0105u, 0x0b0f0109u, 0x0b0f0505u, 0x0d010303u, 0x0d010307u,
    0x0d01030bu, 0x0d010703u, 0x0d010707u, 0x0d010d01u, 0x0d030101u, 0x0d030501u, 0x0d03050fu, 0x0d030d09u,
    0x0d050305u, 0x0d050709u, 0x0d050905u, 0x0d050b0bu, 0x0d050d05u, 0x0d050f01u, 0x0d070101u, 0x0d070309u,
    0x0d070503u, 0x0d070901u, 0x0d09050bu, 0x0d090907u, 0x0d090d05u, 0x0d0b0101u, 0x0d0b0107u, 0x0d0b0709u,
    0x0d0b0d01u, 0x0d0d010bu, 0x0d0d0901u, 0x0d0f0303u, 0x0d0f0307u, 0x0f010101u, 0x0f010109u, 0x0f01010fu,
    0x0f010501u, 0x0f010505u, 0x0f01070du, 0x0f010901u, 0x0f010b09u, 0x0f010d05u, 0x0f030105u, 0x0f030303u,
    0x0f030509u, 0x0f030907u, 0x0f03090bu, 0x0f050103u, 0x0f050109u, 0x0f050301u, 0x0f05030du, 0x0f050503u,
    0x0f050701u, 0x0f050b03u, 0x0f070105u, 0x0f070705u, 0x0f07070bu, 0x0f070b07u, 0x0f090103u, 0x0f09010bu,
    0x0f090307u, 0x0f090501u, 0x0f090b01u, 0x0f0b0505u, 0x0f0b0905u, 0x0f0d0105u, 0x0f0d0703u, 0x0f0f0101u,
};

inline constexpr uint64_t kIQ2SGrid[1024] = {
    0x0808080808080808ull, 0x080808080808082bull, 0x0808080808081919ull, 0x0808080808082b08ull,
    0x0808080808082b2bull, 0x0808080808190819ull, 0x0808080808191908ull, 0x080808080819192bull,
    0x0808080808192b19ull, 0x08080808082b0808ull, 0x08080808082b082bull, 0x08080808082b1919ull,
    0x08080808082b2b08ull, 0x0808080819080819ull, 0x0808080819081908ull, 0x080808081908192bull,
    0x0808080819082b19ull, 0x0808080819190808ull, 0x080808081919082bull, 0x0808080819191919ull,
    0x0808080819192b08ull, 0x08080808192b0819ull, 0x08080808192b1908ull, 0x08080808192b192bull,
    0x08080808192b2b19ull, 0x080808082b080808ull, 0x080808082b08082bull, 0x080808082b081919ull,
    0x080808082b082b08ull, 0x080808082b190819ull, 0x080808082b191908ull, 0x080808082b2b0808ull,
    0x080808082b2b1919ull, 0x080808082b2b2b2bull, 0x0808081908080819ull, 0x0808081908081908ull,
    0x080808190808192bull, 0x0808081908082b19ull, 0x0808081908190808ull, 0x080808190819082bull,
    0x0808081908191919ull, 0x0808081908192b08ull, 0x08080819082b0819ull, 0x08080819082b1908ull,
    0x0808081919080808ull, 0x080808191908082bull, 0x0808081919081919ull, 0x0808081919082b08ull,
    0x0808081919190819ull, 0x0808081919191908ull, 0x080808191919192bull, 0x0808081919192b19ull,
    0x08080819192b0808ull, 0x08080819192b1919ull, 0x08080819192b2b08ull, 0x080808192b080819ull,
    0x080808192b081908ull, 0x080808192b190808ull, 0x080808192b19082bull, 0x080808192b191919ull,
    0x080808192b2b0819ull, 0x080808192b2b1908ull, 0x0808082b08080808ull, 0x0808082b0808082bull,
    0x0808082b08081919ull, 0x0808082b08082b08ull, 0x0808082b08190819ull, 0x0808082b08191908ull,
    0x0808082b082b0808ull, 0x0808082b082b2b2bull, 0x0808082b19080819ull, 0x0808082b19081908ull,
    0x0808082b1908192bull, 0x0808082b19082b19ull, 0x0808082b19190808ull, 0x0808082b19191919ull,
    0x0808082b2b080808ull, 0x0808082b2b081919ull, 0x0808082b2b082b2bull, 0x0808082b2b191908ull,
    0x0808082b2b2b082bull, 0x0808190808080819ull, 0x0808190808081908ull, 0x080819080808192bull,
    0x0808190808082b19ull, 0x0808190808190808ull, 0x080819080819082bull, 0x0808190808191919ull,
    0x0808190808192b08ull, 0x08081908082b0819ull, 0x08081908082b1908ull, 0x08081908082b192bull,
    0x08081908082b2b19ull, 0x0808190819080808ull, 0x080819081908082bull, 0x0808190819081919ull,
    0x0808190819082b08ull, 0x0808190819082b2bull, 0x0808190819190819ull, 0x0808190819191908ull,
    0x080819081919192bull, 0x0808190819192b19ull, 0x08081908192b0808ull, 0x08081908192b082bull,
    0x08081908192b1919ull, 0x080819082b080819ull, 0x080819082b081908ull, 0x080819082b08192bull,
    0x080819082b082b19ull, 0x080819082b190808ull, 0x080819082b191919ull, 0x080819082b192b08ull,
    0x080819082b2b0819ull, 0x080819082b2b1908ull, 0x0808191908080808ull, 0x080819190808082bull,
    0x0808191908081919ull, 0x0808191908082b08ull, 0x0808191908082b2bull, 0x0808191908190819ull,
    0x0808191908191908ull, 0x080819190819192bull, 0x0808191908192b19ull, 0x08081919082b0808ull,
    0x08081919082b1919ull, 0x08081919082b2b08ull, 0x0808191919080819ull, 0x0808191919081908ull,
    0x080819191908192bull, 0x0808191919082b19ull, 0x0808191919190808ull, 0x080819191919082bull,
    0x0808191919191919ull, 0x0808191919192b08ull, 0x08081919192b0819ull, 0x08081919192b1908ull,
    0x080819192b080808ull, 0x080819192b08082bull, 0x080819192b081919ull, 0x080819192b082b08ull,
    0x080819192b190819ull, 0x080819192b191908ull, 0x080819192b2b0808ull, 0x0808192b08080819ull,
    0x0808192b08081908ull, 0x0808192b0808192bull, 0x0808192b08082b19ull, 0x0808192b08190808ull,
    0x0808192b08191919ull, 0x0808192b19080808ull, 0x0808192b19081919ull, 0x0808192b19082b08ull,
    0x0808192b19190819ull, 0x0808192b19191908ull, 0x0808192b192b0808ull, 0x0808192b2b080819ull,
    0x0808192b2b081908ull, 0x0808192b2b190808ull, 0x08082b0808080808ull, 0x08082b080808082bull,
    0x08082b0808081919ull, 0x08082b0808082b08ull, 0x08082b0808190819ull, 0x08082b0808191908ull,
    0x08082b080819192bull, 0x08082b0808192b19ull, 0x08082b08082b0808ull, 0x08082b08082b1919ull,
    0x08082b08082b2b2bull, 0x08082b0819080819ull, 0x08082b0819081908ull, 0x08082b081908192bull,
    0x08082b0819082b19ull, 0x08082b0819190808ull, 0x08082b081919082bull, 0x08082b0819191919ull,
    0x08082b0819192b08ull, 0x08082b08192b0819ull, 0x08082b08192b1908ull, 0x08082b082b080808ull,
    0x08082b082b081919ull, 0x08082b082b191908ull, 0x08082b082b2b2b2bull, 0x08082b1908080819ull,
    0x08082b1908081908ull, 0x08082b1908190808ull, 0x08082b190819082bull, 0x08082b1908191919ull,
    0x08082b1908192b08ull, 0x08082b19082b0819ull, 0x08082b1919080808ull, 0x08082b1919081919ull,
    0x08082b1919082b08ull, 0x08082b1919190819ull, 0x08082b1919191908ull, 0x08082b19192b0808ull,
    0x08082b192b080819ull, 0x08082b192b190808ull, 0x08082b2b08080808ull, 0x08082b2b08190819ull,
    0x08082b2b08191908ull, 0x08082b2b082b082bull, 0x08082b2b082b2b08ull, 0x08082b2b082b2b2bull,
    0x08082b2b19190808ull, 0x08082b2b2b192b19ull, 0x0819080808080819ull, 0x0819080808081908ull,
    0x081908080808192bull, 0x0819080808082b19ull, 0x0819080808190808ull, 0x081908080819082bull,
    0x0819080808191919ull, 0x0819080808192b08ull, 0x08190808082b0819ull, 0x08190808082b1908ull,
    0x08190808082b192bull, 0x0819080819080808ull, 0x081908081908082bull, 0x0819080819081919ull,
    0x0819080819082b08ull, 0x0819080819190819ull, 0x0819080819191908ull, 0x081908081919192bull,
    0x0819080819192b19ull, 0x08190808192b0808ull, 0x08190808192b082bull, 0x08190808192b1919ull,
    0x08190808192b2b08ull, 0x081908082b080819ull, 0x081908082b081908ull, 0x081908082b08192bull,
    0x081908082b190808ull, 0x081908082b191919ull, 0x081908082b192b08ull, 0x081908082b2b0819ull,
    0x081908082b2b1908ull, 0x0819081908080808ull, 0x081908190808082bull, 0x0819081908081919ull,
    0x0819081908082b08ull, 0x0819081908082b2bull, 0x0819081908190819ull, 0x0819081908191908ull,
    0x081908190819192bull, 0x0819081908192b19ull, 0x08190819082b0808ull, 0x08190819082b082bull,
    0x08190819082b1919ull, 0x08190819082b2b08ull, 0x0819081919080819ull, 0x0819081919081908ull,
    0x081908191908192bull, 0x0819081919082b19ull, 0x0819081919190808ull, 0x081908191919082bull,
    0x0819081919191919ull, 0x0819081919192b08ull, 0x08190819192b0819ull, 0x08190819192b1908ull,
    0x081908192b080808ull, 0x081908192b08082bull, 0x081908192b081919ull, 0x081908192b082b08ull,
    0x081908192b190819ull, 0x081908192b191908ull, 0x0819082b08080819ull, 0x0819082b08081908ull,
    0x0819082b08082b19ull, 0x0819082b08190808ull, 0x0819082b08191919ull, 0x0819082b082b0819ull,
    0x0819082b082b1908ull, 0x0819082b19080808ull, 0x0819082b19081919ull, 0x0819082b19190819ull,
    0x0819082b19191908ull, 0x0819082b2b080819ull, 0x0819082b2b081908ull, 0x0819082b2b190808ull,
    0x0819190808080808ull, 0x081919080808082bull, 0x0819190808081919ull, 0x0819190808082b08ull,
    0x0819190808190819ull, 0x0819190808191908ull, 0x081919080819192bull, 0x0819190808192b19ull,
    0x08191908082b0808ull, 0x08191908082b1919ull, 0x08191908082b2b08ull, 0x0819190819080819ull,
    0x0819190819081908ull, 0x081919081908192bull, 0x0819190819082b19ull, 0x0819190819190808ull,
    0x081919081919082bull, 0x0819190819191919ull, 0x0819190819192b08ull, 0x08191908192b0819ull,
    0x08191908192b1908ull, 0x081919082b080808ull, 0x081919082b08082bull, 0x081919082b081919ull,
    0x081919082b082b08ull, 0x081919082b190819ull, 0x081919082b191908ull, 0x081919082b2b0808ull,
    0x0819191908080819ull, 0x0819191908081908ull, 0x081919190808192bull, 0x0819191908082b19ull,
    0x0819191908190808ull, 0x081919190819082bull, 0x0819191908191919ull, 0x0819191908192b08ull,
    0x08191919082b0819ull, 0x08191919082b1908ull, 0x0819191919080808ull, 0x081919191908082bull,
    0x0819191919081919ull, 0x0819191919082b08ull, 0x0819191919190819ull, 0x0819191919191908ull,
    0x08191919192b0808ull, 0x081919192b080819ull, 0x081919192b081908ull, 0x081919192b190808ull,
    0x0819192b08080808ull, 0x0819192b08081919ull, 0x0819192b08082b08ull, 0x0819192b08190819ull,
    0x0819192b08191908ull, 0x0819192b082b0808ull, 0x0819192b19080819ull, 0x0819192b19081908ull,
    0x0819192b19190808ull, 0x0819192b2b080808ull, 0x0819192b2b2b2b2bull, 0x08192b0808080819ull,
    0x08192b0808081908ull, 0x08192b080808192bull, 0x08192b0808082b19ull, 0x08192b0808190808ull,
    0x08192b0808191919ull, 0x08192b0808192b08ull, 0x08192b08082b0819ull, 0x08192b0819080808ull,
    0x08192b081908082bull, 0x08192b0819081919ull, 0x08192b0819082b08ull, 0x08192b0819190819ull,
    0x08192b0819191908ull, 0x08192b08192b0808ull, 0x08192b082b080819ull, 0x08192b082b081908ull,
    0x08192b1908080808ull, 0x08192b190808082bull, 0x08192b1908081919ull, 0x08192b1908082b08ull,
    0x08192b1908190819ull, 0x08192b1908191908ull, 0x08192b19082b0808ull, 0x08192b1919080819ull,
    0x08192b1919081908ull, 0x08192b1919190808ull, 0x08192b19192b2b19ull, 0x08192b192b2b082bull,
    0x08192b2b08081908ull, 0x08192b2b08190808ull, 0x08192b2b19080808ull, 0x08192b2b1919192bull,
    0x082b080808080808ull, 0x082b08080808082bull, 0x082b080808081919ull, 0x082b080808082b08ull,
    0x082b080808190819ull, 0x082b080808191908ull, 0x082b08080819192bull, 0x082b080808192b19ull,
    0x082b0808082b0808ull, 0x082b0808082b1919ull, 0x082b0808082b2b2bull, 0x082b080819080819ull,
    0x082b080819081908ull, 0x082b080819190808ull, 0x082b08081919082bull, 0x082b080819191919ull,
    0x082b0808192b1908ull, 0x082b08082b080808ull, 0x082b08082b082b2bull, 0x082b08082b191908ull,
    0x082b08082b2b2b2bull, 0x082b081908080819ull, 0x082b081908081908ull, 0x082b081908190808ull,
    0x082b08190819082bull, 0x082b081908191919ull, 0x082b0819082b0819ull, 0x082b081919080808ull,
    0x082b08191908082bull, 0x082b081919081919ull, 0x082b081919190819ull, 0x082b081919191908ull,
    0x082b0819192b0808ull, 0x082b08192b080819ull, 0x082b08192b081908ull, 0x082b08192b190808ull,
    0x082b082b08080808ull, 0x082b082b08082b2bull, 0x082b082b082b082bull, 0x082b082b082b2b08ull,
    0x082b082b082b2b2bull, 0x082b082b19081908ull, 0x082b082b19190808ull, 0x082b082b2b082b08ull,
    0x082b082b2b082b2bull, 0x082b082b2b2b2b08ull, 0x082b190808080819ull, 0x082b190808081908ull,
    0x082b19080808192bull, 0x082b190808082b19ull, 0x082b190808190808ull, 0x082b190808191919ull,
    0x082b190808192b08ull, 0x082b1908082b0819ull, 0x082b1908082b1908ull, 0x082b190819080808ull,
    0x082b19081908082bull, 0x082b190819081919ull, 0x082b190819082b08ull, 0x082b190819190819ull,
    0x082b190819191908ull, 0x082b1908192b0808ull, 0x082b19082b080819ull, 0x082b19082b081908ull,
    0x082b19082b190808ull, 0x082b191908080808ull, 0x082b191908081919ull, 0x082b191908082b08ull,
    0x082b191908190819ull, 0x082b191908191908ull, 0x082b1919082b0808ull, 0x082b191919080819ull,
    0x082b191919081908ull, 0x082b191919190808ull, 0x082b1919192b192bull, 0x082b19192b080808ull,
    0x082b192b08080819ull, 0x082b192b08081908ull, 0x082b192b08190808ull, 0x082b192b19080808ull,
    0x082b192b19192b19ull, 0x082b2b0808080808ull, 0x082b2b0808081919ull, 0x082b2b0808190819ull,
    0x082b2b0808191908ull, 0x082b2b0819080819ull, 0x082b2b0819081908ull, 0x082b2b0819190808ull,
    0x082b2b082b082b2bull, 0x082b2b082b2b2b2bull, 0x082b2b1908080819ull, 0x082b2b1908081908ull,
    0x082b2b1908190808ull, 0x082b2b192b191919ull, 0x082b2b2b08082b2bull, 0x082b2b2b082b082bull,
    0x082b2b2b192b1908ull, 0x082b2b2b2b082b08ull, 0x082b2b2b2b082b2bull, 0x1908080808080819ull,
    0x1908080808081908ull, 0x190808080808192bull, 0x1908080808082b19ull, 0x1908080808190808ull,
    0x190808080819082bull, 0x1908080808191919ull, 0x1908080808192b08ull, 0x1908080808192b2bull,
    0x19080808082b0819ull, 0x19080808082b1908ull, 0x19080808082b192bull, 0x1908080819080808ull,
    0x190808081908082bull, 0x1908080819081919ull, 0x1908080819082b08ull, 0x1908080819082b2bull,
    0x1908080819190819ull, 0x1908080819191908ull, 0x190808081919192bull, 0x1908080819192b19ull,
    0x19080808192b0808ull, 0x19080808192b082bull, 0x19080808192b1919ull, 0x190808082b080819ull,
    0x190808082b081908ull, 0x190808082b190808ull, 0x190808082b191919ull, 0x190808082b192b08ull,
    0x190808082b2b0819ull, 0x190808082b2b1908ull, 0x1908081908080808ull, 0x190808190808082bull,
    0x1908081908081919ull, 0x1908081908082b08ull, 0x1908081908190819ull, 0x1908081908191908ull,
    0x190808190819192bull, 0x1908081908192b19ull, 0x19080819082b0808ull, 0x19080819082b082bull,
    0x19080819082b1919ull, 0x1908081919080819ull, 0x1908081919081908ull, 0x190808191908192bull,
    0x1908081919082b19ull, 0x1908081919190808ull, 0x190808191919082bull, 0x1908081919191919ull,
    0x1908081919192b08ull, 0x19080819192b0819ull, 0x19080819192b1908ull, 0x190808192b080808ull,
    0x190808192b08082bull, 0x190808192b081919ull, 0x190808192b082b08ull, 0x190808192b190819ull,
    0x190808192b191908ull, 0x190808192b2b0808ull, 0x1908082b08080819ull, 0x1908082b08081908ull,
    0x1908082b08190808ull, 0x1908082b0819082bull, 0x1908082b08191919ull, 0x1908082b08192b08ull,
    0x1908082b082b1908ull, 0x1908082b19080808ull, 0x1908082b19081919ull, 0x1908082b19082b08ull,
    0x1908082b19190819ull, 0x1908082b19191908ull, 0x1908082b192b0808ull, 0x1908082b2b080819ull,
    0x1908082b2b081908ull, 0x1908190808080808ull, 0x190819080808082bull, 0x1908190808081919ull,
    0x1908190808082b08ull, 0x1908190808082b2bull, 0x1908190808190819ull, 0x1908190808191908ull,
    0x190819080819192bull, 0x1908190808192b19ull, 0x19081908082b0808ull, 0x19081908082b082bull,
    0x19081908082b1919ull, 0x19081908082b2b08ull, 0x1908190819080819ull, 0x1908190819081908ull,
    0x190819081908192bull, 0x1908190819082b19ull, 0x1908190819190808ull, 0x190819081919082bull,
    0x1908190819191919ull, 0x1908190819192b08ull, 0x19081908192b0819ull, 0x19081908192b1908ull,
    0x190819082b080808ull, 0x190819082b08082bull, 0x190819082b081919ull, 0x190819082b082b08ull,
    0x190819082b190819ull, 0x190819082b191908ull, 0x190819082b2b0808ull, 0x1908191908080819ull,
    0x1908191908081908ull, 0x190819190808192bull, 0x1908191908082b19ull, 0x1908191908190808ull,
    0x190819190819082bull, 0x1908191908191919ull, 0x1908191908192b08ull, 0x19081919082b0819ull,
    0x19081919082b1908ull, 0x1908191919080808ull, 0x190819191908082bull, 0x1908191919081919ull,
    0x1908191919082b08ull, 0x1908191919190819ull, 0x1908191919191908ull, 0x19081919192b0808ull,
    0x19081919192b2b2bull, 0x190819192b080819ull, 0x190819192b081908ull, 0x190819192b190808ull,
    0x1908192b08080808ull, 0x1908192b0808082bull, 0x1908192b08081919ull, 0x1908192b08082b08ull,
    0x1908192b08190819ull, 0x1908192b08191908ull, 0x1908192b082b0808ull, 0x1908192b19080819ull,
    0x1908192b19081908ull, 0x1908192b19190808ull, 0x1908192b2b080808ull, 0x1908192b2b2b1919ull,
    0x19082b0808080819ull, 0x19082b0808081908ull, 0x19082b0808082b19ull, 0x19082b0808190808ull,
    0x19082b080819082bull, 0x19082b0808191919ull, 0x19082b0808192b08ull, 0x19082b08082b0819ull,
    0x19082b08082b1908ull, 0x19082b0819080808ull, 0x19082b081908082bull, 0x19082b0819081919ull,
    0x19082b0819082b08ull, 0x19082b0819190819ull, 0x19082b0819191908ull, 0x19082b08192b0808ull,
    0x19082b082b081908ull, 0x19082b082b190808ull, 0x19082b1908080808ull, 0x19082b190808082bull,
    0x19082b1908081919ull, 0x19082b1908082b08ull, 0x19082b1908190819ull, 0x19082b1908191908ull,
    0x19082b19082b0808ull, 0x19082b1919080819ull, 0x19082b1919081908ull, 0x19082b1919190808ull,
    0x19082b192b080808ull, 0x19082b192b19192bull, 0x19082b2b08080819ull, 0x19082b2b08081908ull,
    0x19082b2b08190808ull, 0x19082b2b19080808ull, 0x1919080808080808ull, 0x191908080808082bull,
    0x1919080808081919ull, 0x1919080808082b08ull, 0x1919080808190819ull, 0x1919080808191908ull,
    0x191908080819192bull, 0x1919080808192b19ull, 0x19190808082b0808ull, 0x19190808082b082bull,
    0x19190808082b1919ull, 0x19190808082b2b08ull, 0x1919080819080819ull, 0x1919080819081908ull,
    0x191908081908192bull, 0x1919080819082b19ull, 0x1919080819190808ull, 0x191908081919082bull,
    0x1919080819191919ull, 0x1919080819192b08ull, 0x19190808192b0819ull, 0x19190808192b1908ull,
    0x191908082b080808ull, 0x191908082b08082bull, 0x191908082b081919ull, 0x191908082b082b08ull,
    0x191908082b190819ull, 0x191908082b191908ull, 0x1919081908080819ull, 0x1919081908081908ull,
    0x191908190808192bull, 0x1919081908082b19ull, 0x1919081908190808ull, 0x191908190819082bull,
    0x1919081908191919ull, 0x1919081908192b08ull, 0x19190819082b0819ull, 0x19190819082b1908ull,
    0x1919081919080808ull, 0x191908191908082bull, 0x1919081919081919ull, 0x1919081919082b08ull,
    0x1919081919190819ull, 0x1919081919191908ull, 0x19190819192b0808ull, 0x191908192b080819ull,
    0x191908192b081908ull, 0x191908192b190808ull, 0x1919082b08080808ull, 0x1919082b08081919ull,
    0x1919082b08082b08ull, 0x1919082b08190819ull, 0x1919082b08191908ull, 0x1919082b082b0808ull,
    0x1919082b19080819ull, 0x1919082b19081908ull, 0x1919082b19190808ull, 0x1919082b192b2b19ull,
    0x1919082b2b080808ull, 0x1919190808080819ull, 0x1919190808081908ull, 0x191919080808192bull,
    0x1919190808082b19ull, 0x1919190808190808ull, 0x191919080819082bull, 0x1919190808191919ull,
    0x1919190808192b08ull, 0x19191908082b0819ull, 0x19191908082b1908ull, 0x1919190819080808ull,
    0x191919081908082bull, 0x1919190819081919ull, 0x1919190819082b08ull, 0x1919190819190819ull,
    0x1919190819191908ull, 0x19191908192b0808ull, 0x191919082b080819ull, 0x191919082b081908ull,
    0x191919082b190808ull, 0x1919191908080808ull, 0x191919190808082bull, 0x1919191908081919ull,
    0x1919191908082b08ull, 0x1919191908190819ull, 0x1919191908191908ull, 0x19191919082b0808ull,
    0x1919191919080819ull, 0x1919191919081908ull, 0x1919191919190808ull, 0x191919192b080808ull,
    0x1919192b08080819ull, 0x1919192b08081908ull, 0x1919192b08190808ull, 0x1919192b082b192bull,
    0x1919192b19080808ull, 0x19192b0808080808ull, 0x19192b080808082bull, 0x19192b0808081919ull,
    0x19192b0808082b08ull, 0x19192b0808190819ull, 0x19192b0808191908ull, 0x19192b08082b0808ull,
    0x19192b0819080819ull, 0x19192b0819081908ull, 0x19192b0819190808ull, 0x19192b0819192b2bull,
    0x19192b082b080808ull, 0x19192b1908080819ull, 0x19192b1908081908ull, 0x19192b1908190808ull,
    0x19192b1919080808ull, 0x19192b2b08080808ull, 0x19192b2b08192b19ull, 0x19192b2b2b081919ull,
    0x19192b2b2b2b2b08ull, 0x192b080808080819ull, 0x192b080808081908ull, 0x192b08080808192bull,
    0x192b080808190808ull, 0x192b08080819082bull, 0x192b080808191919ull, 0x192b080808192b08ull,
    0x192b0808082b0819ull, 0x192b0808082b1908ull, 0x192b080819080808ull, 0x192b080819081919ull,
    0x192b080819082b08ull, 0x192b080819190819ull, 0x192b080819191908ull, 0x192b0808192b0808ull,
    0x192b08082b081908ull, 0x192b08082b190808ull, 0x192b081908080808ull, 0x192b08190808082bull,
    0x192b081908081919ull, 0x192b081908082b08ull, 0x192b081908190819ull, 0x192b081908191908ull,
    0x192b0819082b0808ull, 0x192b081919080819ull, 0x192b081919081908ull, 0x192b081919190808ull,
    0x192b08192b080808ull, 0x192b08192b192b19ull, 0x192b082b08081908ull, 0x192b082b08190808ull,
    0x192b082b19080808ull, 0x192b082b1919192bull, 0x192b082b2b2b0819ull, 0x192b190808080808ull,
    0x192b190808081919ull, 0x192b190808082b08ull, 0x192b190808190819ull, 0x192b190808191908ull,
    0x192b1908082b0808ull, 0x192b190819080819ull, 0x192b190819081908ull, 0x192b190819190808ull,
    0x192b19082b080808ull, 0x192b191908080819ull, 0x192b191908081908ull, 0x192b191908190808ull,
    0x192b191919080808ull, 0x192b191919082b2bull, 0x192b1919192b2b08ull, 0x192b19192b19082bull,
    0x192b192b08080808ull, 0x192b192b2b191908ull, 0x192b2b0808080819ull, 0x192b2b0808081908ull,
    0x192b2b0808190808ull, 0x192b2b08192b1919ull, 0x192b2b082b192b08ull, 0x192b2b1908080808ull,
    0x192b2b19082b2b2bull, 0x192b2b2b1908082bull, 0x192b2b2b2b2b0819ull, 0x2b08080808080808ull,
    0x2b0808080808082bull, 0x2b08080808081919ull, 0x2b08080808082b08ull, 0x2b08080808190819ull,
    0x2b08080808191908ull, 0x2b08080808192b19ull, 0x2b080808082b0808ull, 0x2b080808082b1919ull,
    0x2b08080819080819ull, 0x2b08080819081908ull, 0x2b08080819190808ull, 0x2b0808081919082bull,
    0x2b08080819191919ull, 0x2b08080819192b08ull, 0x2b080808192b0819ull, 0x2b0808082b080808ull,
    0x2b0808082b081919ull, 0x2b0808082b190819ull, 0x2b0808082b191908ull, 0x2b08081908080819ull,
    0x2b08081908081908ull, 0x2b08081908082b19ull, 0x2b08081908190808ull, 0x2b0808190819082bull,
    0x2b08081908191919ull, 0x2b08081908192b08ull, 0x2b080819082b0819ull, 0x2b080819082b1908ull,
    0x2b08081919080808ull, 0x2b0808191908082bull, 0x2b08081919081919ull, 0x2b08081919082b08ull,
    0x2b08081919190819ull, 0x2b08081919191908ull, 0x2b0808192b080819ull, 0x2b0808192b081908ull,
    0x2b0808192b190808ull, 0x2b0808192b2b2b19ull, 0x2b08082b08080808ull, 0x2b08082b08081919ull,
    0x2b08082b08082b2bull, 0x2b08082b08190819ull, 0x2b08082b08191908ull, 0x2b08082b19080819ull,
    0x2b08082b19081908ull, 0x2b08082b19190808ull, 0x2b08190808080819ull, 0x2b08190808081908ull,
    0x2b0819080808192bull, 0x2b08190808082b19ull, 0x2b08190808190808ull, 0x2b0819080819082bull,
    0x2b08190808191919ull, 0x2b08190808192b08ull, 0x2b081908082b0819ull, 0x2b08190819080808ull,
    0x2b0819081908082bull, 0x2b08190819081919ull, 0x2b08190819082b08ull, 0x2b08190819190819ull,
    0x2b08190819191908ull, 0x2b081908192b0808ull, 0x2b0819082b080819ull, 0x2b0819082b081908ull,
    0x2b0819082b190808ull, 0x2b08191908080808ull, 0x2b0819190808082bull, 0x2b08191908081919ull,
    0x2b08191908082b08ull, 0x2b08191908190819ull, 0x2b08191908191908ull, 0x2b081919082b0808ull,
    0x2b08191919080819ull, 0x2b08191919081908ull, 0x2b08191919190808ull, 0x2b0819192b080808ull,
    0x2b0819192b082b2bull, 0x2b08192b08080819ull, 0x2b08192b08081908ull, 0x2b08192b08190808ull,
    0x2b08192b082b2b19ull, 0x2b08192b19080808ull, 0x2b082b0808080808ull, 0x2b082b0808081919ull,
    0x2b082b0808190819ull, 0x2b082b0808191908ull, 0x2b082b0819080819ull, 0x2b082b0819081908ull,
    0x2b082b0819190808ull, 0x2b082b082b2b082bull, 0x2b082b1908080819ull, 0x2b082b1908081908ull,
    0x2b082b1919080808ull, 0x2b082b19192b1919ull, 0x2b082b2b082b082bull, 0x2b082b2b19192b08ull,
    0x2b082b2b19192b2bull, 0x2b082b2b2b08082bull, 0x2b082b2b2b2b082bull, 0x2b19080808080819ull,
    0x2b19080808081908ull, 0x2b19080808082b19ull, 0x2b19080808190808ull, 0x2b1908080819082bull,
    0x2b19080808191919ull, 0x2b19080808192b08ull, 0x2b190808082b1908ull, 0x2b19080819080808ull,
    0x2b1908081908082bull, 0x2b19080819081919ull, 0x2b19080819082b08ull, 0x2b19080819190819ull,
    0x2b19080819191908ull, 0x2b190808192b0808ull, 0x2b1908082b080819ull, 0x2b1908082b081908ull,
    0x2b1908082b190808ull, 0x2b19081908080808ull, 0x2b19081908081919ull, 0x2b19081908190819ull,
    0x2b19081908191908ull, 0x2b19081919080819ull, 0x2b19081919081908ull, 0x2b19081919190808ull,
    0x2b19081919192b2bull, 0x2b19082b08080819ull, 0x2b19082b08081908ull, 0x2b19082b08190808ull,
    0x2b19082b19080808ull, 0x2b19082b2b2b192bull, 0x2b19190808080808ull, 0x2b1919080808082bull,
    0x2b19190808081919ull, 0x2b19190808082b08ull, 0x2b19190808190819ull, 0x2b19190808191908ull,
    0x2b191908082b0808ull, 0x2b19190819080819ull, 0x2b19190819081908ull, 0x2b19190819190808ull,
    0x2b1919082b080808ull, 0x2b1919082b19192bull, 0x2b19191908080819ull, 0x2b19191908081908ull,
    0x2b19191908190808ull, 0x2b19191919080808ull, 0x2b1919192b192b08ull, 0x2b1919192b2b0819ull,
    0x2b19192b08080808ull, 0x2b19192b1908192bull, 0x2b19192b192b1908ull, 0x2b192b0808080819ull,
    0x2b192b0808081908ull, 0x2b192b0808190808ull, 0x2b192b08082b192bull, 0x2b192b0819080808ull,
    0x2b192b082b2b2b19ull, 0x2b192b1908080808ull, 0x2b192b1919082b19ull, 0x2b192b191919082bull,
    0x2b192b2b2b190808ull, 0x2b2b080808080808ull, 0x2b2b080808081919ull, 0x2b2b080808082b2bull,
    0x2b2b080808191908ull, 0x2b2b0808082b082bull, 0x2b2b0808082b2b2bull, 0x2b2b080819080819ull,
    0x2b2b080819081908ull, 0x2b2b080819190808ull, 0x2b2b08082b2b082bull, 0x2b2b08082b2b2b2bull,
    0x2b2b081919080808ull, 0x2b2b0819192b1919ull, 0x2b2b082b0808082bull, 0x2b2b082b08082b2bull,
    0x2b2b082b082b082bull, 0x2b2b082b082b2b08ull, 0x2b2b082b082b2b2bull, 0x2b2b082b2b08082bull,
    0x2b2b082b2b082b08ull, 0x2b2b082b2b082b2bull, 0x2b2b082b2b2b2b08ull, 0x2b2b190808080819ull,
    0x2b2b190808081908ull, 0x2b2b190808190808ull, 0x2b2b190819080808ull, 0x2b2b19082b082b19ull,
    0x2b2b19082b2b1908ull, 0x2b2b191908080808ull, 0x2b2b191908192b19ull, 0x2b2b192b19190819ull,
    0x2b2b2b0808082b2bull, 0x2b2b2b08082b2b08ull, 0x2b2b2b082b2b082bull, 0x2b2b2b1919191908ull,
    0x2b2b2b192b08192bull, 0x2b2b2b2b08082b08ull, 0x2b2b2b2b08082b2bull, 0x2b2b2b2b082b0808ull,
    0x2b2b2b2b082b082bull, 0x2b2b2b2b082b2b08ull, 0x2b2b2b2b2b082b08ull, 0x2b2b2b2b2b2b2b2bull,
};

}  // namespace detail

inline bool verify_ggml_block_layouts() noexcept {
    return ggml_type_size(GGML_TYPE_Q4_K)    == sizeof(detail::BlockQ4K)    && ggml_blck_size(GGML_TYPE_Q4_K)    == static_cast<int64_t>(detail::kQKK) &&
           ggml_type_size(GGML_TYPE_Q6_K)    == sizeof(detail::BlockQ6K)    && ggml_blck_size(GGML_TYPE_Q6_K)    == static_cast<int64_t>(detail::kQKK) &&
           ggml_type_size(GGML_TYPE_IQ3_XXS) == sizeof(detail::BlockIQ3XXS) && ggml_blck_size(GGML_TYPE_IQ3_XXS) == static_cast<int64_t>(detail::kQKK) &&
           ggml_type_size(GGML_TYPE_IQ3_S)   == sizeof(detail::BlockIQ3S)   && ggml_blck_size(GGML_TYPE_IQ3_S)   == static_cast<int64_t>(detail::kQKK) &&
           ggml_type_size(GGML_TYPE_IQ2_S)   == sizeof(detail::BlockIQ2S)   && ggml_blck_size(GGML_TYPE_IQ2_S)   == static_cast<int64_t>(detail::kQKK);
}

// 1. IQ3_S (110 B / 256 elems) -> Q4_K (144 B / 256 elems).
// Exact: IQ3_S grid values are odd +/-{1,3,5,7,9,11,13,15}, so q = (v + 15) / 2 in [0..15]
// satisfies v = 2*q - 15; Q4_K uses d_q4k = 2*d, dmin_q4k = 15*d, sc = m = 1 + 2*sc4.
inline bool transcode_iq3_s_to_q4_k(
    const uint8_t* src,
    size_t src_bytes,
    uint8_t* dst,
    size_t dst_bytes,
    size_t n_elements) noexcept {
    if (!src || !dst || (n_elements % detail::kQKK) != 0u) {
        return false;
    }
    const size_t nb = n_elements / detail::kQKK;
    if (nb > (std::numeric_limits<size_t>::max)() / sizeof(detail::BlockIQ3S) ||
        nb > (std::numeric_limits<size_t>::max)() / sizeof(detail::BlockQ4K)) {
        return false;
    }
    if (src_bytes != nb * sizeof(detail::BlockIQ3S) ||
        dst_bytes != nb * sizeof(detail::BlockQ4K)) {
        return false;
    }

    for (size_t i = 0; i < nb; ++i) {
        detail::BlockIQ3S sb{};
        std::memcpy(&sb, src + i * sizeof(detail::BlockIQ3S), sizeof(sb));
        const float d = detail::safe_fp16_to_fp32(sb.d);

        detail::BlockQ4K ob{};
        ob.d    = detail::safe_fp32_to_fp16(2.0f * d);
        ob.dmin = detail::safe_fp32_to_fp16(15.0f * d);

        uint8_t ls[8] = {};
        uint8_t lm[8] = {};
        uint8_t q[detail::kQKK] = {};

        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t sc4 = (ib32 & 1) == 0
                ? static_cast<uint8_t>(sb.scales[ib32 / 2] & 0x0Fu)
                : static_cast<uint8_t>(sb.scales[ib32 / 2] >> 4);
            const uint8_t sc = static_cast<uint8_t>(1u + 2u * sc4);
            ls[ib32] = sc;
            lm[ib32] = sc;

            const uint8_t* qs_p = sb.qs + 8 * ib32;
            const uint32_t qh_b = sb.qh[ib32];
            const uint8_t* sg_p = sb.signs + 4 * ib32;

            for (int l = 0; l < 4; ++l) {
                const uint32_t idx1 = static_cast<uint32_t>(qs_p[2 * l + 0]) | ((qh_b << (8 - 2 * l)) & 256u);
                const uint32_t idx2 = static_cast<uint32_t>(qs_p[2 * l + 1]) | ((qh_b << (7 - 2 * l)) & 256u);
                const uint32_t g1 = detail::kIQ3SGrid[idx1];
                const uint32_t g2 = detail::kIQ3SGrid[idx2];
                const uint8_t sign_b = sg_p[l];
                const int base = 32 * ib32 + 8 * l;

                for (int j = 0; j < 4; ++j) {
                    const int mag1 = static_cast<int>((g1 >> (8 * j)) & 0xFFu);
                    const int v1 = (sign_b & (1u << j)) ? -mag1 : mag1;
                    q[base + j] = static_cast<uint8_t>((v1 + 15) >> 1);

                    const int mag2 = static_cast<int>((g2 >> (8 * j)) & 0xFFu);
                    const int v2 = (sign_b & (1u << (j + 4))) ? -mag2 : mag2;
                    q[base + 4 + j] = static_cast<uint8_t>((v2 + 15) >> 1);
                }
            }
        }

        detail::pack_q4_k_scales_and_qs(ob, ls, lm, q);
        std::memcpy(dst + i * sizeof(detail::BlockQ4K), &ob, sizeof(ob));
    }
    return true;
}

// 2. IQ3_XXS (98 B / 256 elems) -> Q6_K (210 B / 256 elems).
// Exact: IQ3_XXS grid bytes are even {4,12,20,28,36,44,52,62}, so half-values
// +/-(g/2) = +/-{2,6,10,14,18,22,26,31} fit exactly in Q6_K's [-32, 31] range with
// d_q6k = 0.5*d and scales[2*ib32 + 0..1] = 1 + 2*sc4.
inline bool transcode_iq3_xxs_to_q6_k(
    const uint8_t* src,
    size_t src_bytes,
    uint8_t* dst,
    size_t dst_bytes,
    size_t n_elements) noexcept {
    if (!src || !dst || (n_elements % detail::kQKK) != 0u) {
        return false;
    }
    const size_t nb = n_elements / detail::kQKK;
    if (nb > (std::numeric_limits<size_t>::max)() / sizeof(detail::BlockIQ3XXS) ||
        nb > (std::numeric_limits<size_t>::max)() / sizeof(detail::BlockQ6K)) {
        return false;
    }
    if (src_bytes != nb * sizeof(detail::BlockIQ3XXS) ||
        dst_bytes != nb * sizeof(detail::BlockQ6K)) {
        return false;
    }

    for (size_t i = 0; i < nb; ++i) {
        detail::BlockIQ3XXS sb{};
        std::memcpy(&sb, src + i * sizeof(detail::BlockIQ3XXS), sizeof(sb));
        const float d = detail::safe_fp16_to_fp32(sb.d);

        detail::BlockQ6K ob{};
        ob.d = detail::safe_fp32_to_fp16(0.5f * d);
        int8_t q[detail::kQKK] = {};

        const uint8_t* scales_and_signs = sb.qs + (detail::kQKK / 4u);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint32_t aux32 = 0u;
            std::memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(aux32));
            const int8_t sc = static_cast<int8_t>(1u + 2u * (aux32 >> 28));
            ob.scales[2 * ib32 + 0] = sc;
            ob.scales[2 * ib32 + 1] = sc;

            const uint8_t* qs_p = sb.qs + 8 * ib32;
            for (int l = 0; l < 4; ++l) {
                const uint8_t sign_b = detail::kSignsIQ2XS[(aux32 >> (7 * l)) & 127u];
                const uint32_t g1 = detail::kIQ3XXSGrid[qs_p[2 * l + 0]];
                const uint32_t g2 = detail::kIQ3XXSGrid[qs_p[2 * l + 1]];
                const int base = 32 * ib32 + 8 * l;

                for (int j = 0; j < 4; ++j) {
                    const int half1 = static_cast<int>(((g1 >> (8 * j)) & 0xFFu) >> 1);
                    q[base + j] = static_cast<int8_t>((sign_b & (1u << j)) ? -half1 : half1);

                    const int half2 = static_cast<int>(((g2 >> (8 * j)) & 0xFFu) >> 1);
                    q[base + 4 + j] = static_cast<int8_t>((sign_b & (1u << (j + 4))) ? -half2 : half2);
                }
            }
        }

        detail::pack_q6_k_qs(ob, q);
        std::memcpy(dst + i * sizeof(detail::BlockQ6K), &ob, sizeof(ob));
    }
    return true;
}

// 3. IQ3_XXS (98 B / 256 elems) -> Q4_K (144 B / 256 elems).
// Approx: 14/16 levels +/-(g/4) = +/-{1,3,5,7,9,11,13} are exact; extreme +/-62
// (g/4 = 15.5) clamps to +/-60 (15, 3.2% reduction) with d_q4k = 2*d, dmin_q4k = 15*d,
// sc = m = 1 + 2*sc4.
inline bool transcode_iq3_xxs_to_q4_k(
    const uint8_t* src,
    size_t src_bytes,
    uint8_t* dst,
    size_t dst_bytes,
    size_t n_elements) noexcept {
    if (!src || !dst || (n_elements % detail::kQKK) != 0u) {
        return false;
    }
    const size_t nb = n_elements / detail::kQKK;
    if (nb > (std::numeric_limits<size_t>::max)() / sizeof(detail::BlockIQ3XXS) ||
        nb > (std::numeric_limits<size_t>::max)() / sizeof(detail::BlockQ4K)) {
        return false;
    }
    if (src_bytes != nb * sizeof(detail::BlockIQ3XXS) ||
        dst_bytes != nb * sizeof(detail::BlockQ4K)) {
        return false;
    }

    for (size_t i = 0; i < nb; ++i) {
        detail::BlockIQ3XXS sb{};
        std::memcpy(&sb, src + i * sizeof(detail::BlockIQ3XXS), sizeof(sb));
        const float d = detail::safe_fp16_to_fp32(sb.d);

        detail::BlockQ4K ob{};
        ob.d    = detail::safe_fp32_to_fp16(2.0f * d);
        ob.dmin = detail::safe_fp32_to_fp16(15.0f * d);

        uint8_t ls[8] = {};
        uint8_t lm[8] = {};
        uint8_t q[detail::kQKK] = {};

        const uint8_t* scales_and_signs = sb.qs + (detail::kQKK / 4u);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint32_t aux32 = 0u;
            std::memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(aux32));
            const uint8_t sc = static_cast<uint8_t>(1u + 2u * (aux32 >> 28));
            ls[ib32] = sc;
            lm[ib32] = sc;

            const uint8_t* qs_p = sb.qs + 8 * ib32;
            for (int l = 0; l < 4; ++l) {
                const uint8_t sign_b = detail::kSignsIQ2XS[(aux32 >> (7 * l)) & 127u];
                const uint32_t g1 = detail::kIQ3XXSGrid[qs_p[2 * l + 0]];
                const uint32_t g2 = detail::kIQ3XXSGrid[qs_p[2 * l + 1]];
                const int base = 32 * ib32 + 8 * l;

                for (int j = 0; j < 4; ++j) {
                    const uint32_t raw1 = (g1 >> (8 * j)) & 0xFFu;
                    const int odd1 = (raw1 >= 60u) ? 15 : static_cast<int>(raw1 >> 2);
                    const int v1 = (sign_b & (1u << j)) ? -odd1 : odd1;
                    q[base + j] = static_cast<uint8_t>((v1 + 15) >> 1);

                    const uint32_t raw2 = (g2 >> (8 * j)) & 0xFFu;
                    const int odd2 = (raw2 >= 60u) ? 15 : static_cast<int>(raw2 >> 2);
                    const int v2 = (sign_b & (1u << (j + 4))) ? -odd2 : odd2;
                    q[base + 4 + j] = static_cast<uint8_t>((v2 + 15) >> 1);
                }
            }
        }

        detail::pack_q4_k_scales_and_qs(ob, ls, lm, q);
        std::memcpy(dst + i * sizeof(detail::BlockQ4K), &ob, sizeof(ob));
    }
    return true;
}

// 4. IQ2_S (82 B / 256 elems) -> Q6_K (210 B / 256 elems).
// Approx: 16-elem scales exact (1 + 2*sc4); 3 grid magnitudes {8, 25, 43} map to
// {5, 16, 27} with d_q6k = d * (0.125 * 43 / 27).
inline bool transcode_iq2_s_to_q6_k(
    const uint8_t* src,
    size_t src_bytes,
    uint8_t* dst,
    size_t dst_bytes,
    size_t n_elements) noexcept {
    if (!src || !dst || (n_elements % detail::kQKK) != 0u) {
        return false;
    }
    const size_t nb = n_elements / detail::kQKK;
    if (nb > (std::numeric_limits<size_t>::max)() / sizeof(detail::BlockIQ2S) ||
        nb > (std::numeric_limits<size_t>::max)() / sizeof(detail::BlockQ6K)) {
        return false;
    }
    if (src_bytes != nb * sizeof(detail::BlockIQ2S) ||
        dst_bytes != nb * sizeof(detail::BlockQ6K)) {
        return false;
    }

    constexpr float kIq2sToQ6kScale = 0.125f * (43.0f / 27.0f);
    for (size_t i = 0; i < nb; ++i) {
        detail::BlockIQ2S sb{};
        std::memcpy(&sb, src + i * sizeof(detail::BlockIQ2S), sizeof(sb));
        const float d = detail::safe_fp16_to_fp32(sb.d);

        detail::BlockQ6K ob{};
        ob.d = detail::safe_fp32_to_fp16(d * kIq2sToQ6kScale);
        int8_t q[detail::kQKK] = {};

        const uint8_t* signs_base = sb.qs + (detail::kQKK / 8u);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t sc4_0 = static_cast<uint8_t>(sb.scales[ib32] & 0x0Fu);
            const uint8_t sc4_1 = static_cast<uint8_t>(sb.scales[ib32] >> 4);
            ob.scales[2 * ib32 + 0] = static_cast<int8_t>(1u + 2u * sc4_0);
            ob.scales[2 * ib32 + 1] = static_cast<int8_t>(1u + 2u * sc4_1);

            const uint8_t* qs_p = sb.qs + 4 * ib32;
            const uint8_t* sg_p = signs_base + 4 * ib32;
            const uint32_t qh_b = sb.qh[ib32];

            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = static_cast<uint32_t>(qs_p[l]) | ((qh_b << (8 - 2 * l)) & 0x300u);
                const uint64_t grid = detail::kIQ2SGrid[idx];
                const uint8_t sign_b = sg_p[l];
                const int base = 32 * ib32 + 8 * l;

                for (int j = 0; j < 8; ++j) {
                    const uint32_t g = static_cast<uint32_t>((grid >> (8 * j)) & 0xFFu);
                    const int mag = (g == 8u) ? 5
                        : ((g == 25u) ? 16
                            : ((g == 43u) ? 27
                                : std::min<int>(31, static_cast<int>((g * 27u + 21u) / 43u))));
                    q[base + j] = static_cast<int8_t>((sign_b & (1u << j)) ? -mag : mag);
                }
            }
        }

        detail::pack_q6_k_qs(ob, q);
        std::memcpy(dst + i * sizeof(detail::BlockQ6K), &ob, sizeof(ob));
    }
    return true;
}

inline bool transcode_matrix(
    ggml_type src_type,
    ggml_type dst_type,
    const uint8_t* src,
    size_t src_bytes,
    uint8_t* dst,
    size_t dst_bytes,
    uint32_t n_cols,
    uint32_t n_rows) noexcept {
    if (!src || !dst || n_cols == 0u || n_rows == 0u) {
        return false;
    }
    if (src_type == dst_type) {
        if (src_bytes != dst_bytes) return false;
        if (src_bytes > 0u && dst != src) {
            std::memcpy(dst, src, src_bytes);
        }
        return true;
    }
    if (!verify_ggml_block_layouts()) {
        return false;
    }
    if ((n_cols % static_cast<uint32_t>(detail::kQKK)) != 0u) {
        return false;
    }
    const uint64_t n_elems_u64 = static_cast<uint64_t>(n_cols) * static_cast<uint64_t>(n_rows);
    if (n_elems_u64 > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
        return false;
    }
    const size_t n_elements = static_cast<size_t>(n_elems_u64);
    const size_t exp_src_row = ggml_row_size(src_type, static_cast<int64_t>(n_cols));
    const size_t exp_dst_row = ggml_row_size(dst_type, static_cast<int64_t>(n_cols));
    if (exp_src_row == 0u || exp_dst_row == 0u ||
        src_bytes != exp_src_row * static_cast<size_t>(n_rows) ||
        dst_bytes != exp_dst_row * static_cast<size_t>(n_rows)) {
        return false;
    }

    if (src_type == GGML_TYPE_IQ3_S && dst_type == GGML_TYPE_Q4_K) {
        return transcode_iq3_s_to_q4_k(src, src_bytes, dst, dst_bytes, n_elements);
    }
    if (src_type == GGML_TYPE_IQ3_XXS && dst_type == GGML_TYPE_Q6_K) {
        return transcode_iq3_xxs_to_q6_k(src, src_bytes, dst, dst_bytes, n_elements);
    }
    if (src_type == GGML_TYPE_IQ3_XXS && dst_type == GGML_TYPE_Q4_K) {
        return transcode_iq3_xxs_to_q4_k(src, src_bytes, dst, dst_bytes, n_elements);
    }
    if (src_type == GGML_TYPE_IQ2_S && dst_type == GGML_TYPE_Q6_K) {
        return transcode_iq2_s_to_q6_k(src, src_bytes, dst, dst_bytes, n_elements);
    }
    return false;
}

#endif  // !defined(ACCORD_EXPERT_TRANSCODE_POLICY_ONLY)

}  // namespace accord_expert_transcode
