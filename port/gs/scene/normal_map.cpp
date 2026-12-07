#include "normal_map.h"

#include <algorithm>
#include <cmath>

namespace scn {
namespace {

int inside(int i, int size, Edge edge) {
    if (edge == Edge::clamp) {
        return std::clamp(i, 0, size - 1);
    }
    return ((i % size) + size) % size;
}

// A texel of a width * height image, past its edges as Edge says
class Reader {
public:
    Reader(const std::vector<float> &values, const HeightMap &map) : values_(values), map_(map) {}

    float at(int x, int y) const {
        return values_[size_t(inside(y, int(map_.height), map_.down)) * map_.width +
                       size_t(inside(x, int(map_.width), map_.across))];
    }

private:
    const std::vector<float> &values_;
    const HeightMap &map_;
};

float brightness(uint32_t c) {
    return (0.299f * float(c & 0xFF) + 0.587f * float((c >> 8) & 0xFF) + 0.114f * float((c >> 16) & 0xFF)) / 255.0f;
}

float colour_chroma(uint32_t c) {
    uint32_t r = c & 0xFF;
    uint32_t g = (c >> 8) & 0xFF;
    uint32_t b = (c >> 16) & 0xFF;
    uint32_t hi = std::max({r, g, b});
    uint32_t lo = std::min({r, g, b});
    return float(hi - lo) / 255.0f;
}

uint32_t encode(float sx, float sy, float roughness, float specular) {
    float inv_len = 1.0f / std::sqrt(sx * sx + sy * sy + 1.0f);
    auto signed_byte = [](float v) { return uint32_t(std::clamp(std::lround(v * 127.0f) + 128L, 1L, 255L)); };
    auto unorm_byte = [](float v) { return uint32_t(std::clamp(std::lround(v * 255.0f), 0L, 255L)); };
    return signed_byte(sx * inv_len) | signed_byte(sy * inv_len) << 8 | unorm_byte(roughness) << 16 |
           unorm_byte(specular) << 24;
}

// Separable (1 2 1) blur with texels spaced by step, reusing scratch to avoid repeated allocations.
// Safe when &src == &dst because horizontal reads src into scratch and vertical reads scratch into dst.
void blur_into(const std::vector<float> &src, std::vector<float> &scratch, std::vector<float> &dst,
               const HeightMap &map, int step) {
    const int w = int(map.width);
    const int h = int(map.height);
    for (int y = 0; y < h; y++) {
        const size_t row = size_t(y) * map.width;
        for (int x = 0; x < w; x++) {
            float l = src[row + size_t(inside(x - step, w, map.across))];
            float c = src[row + size_t(x)];
            float r = src[row + size_t(inside(x + step, w, map.across))];
            scratch[row + size_t(x)] = (l + 2.0f * c + r) * 0.25f;
        }
    }
    for (int y = 0; y < h; y++) {
        const size_t row_u = size_t(inside(y - step, h, map.down)) * map.width;
        const size_t row_c = size_t(y) * map.width;
        const size_t row_d = size_t(inside(y + step, h, map.down)) * map.width;
        for (int x = 0; x < w; x++) {
            dst[row_c + size_t(x)] =
                (scratch[row_u + size_t(x)] + 2.0f * scratch[row_c + size_t(x)] + scratch[row_d + size_t(x)]) * 0.25f;
        }
    }
}

// 3x3 edge-preserving bilateral denoise (rational Cauchy range weight): smooths 4-bit palette dithering inside flat
// regions while preserving crisp masonry joints, wood seams, and stone edges.
void bilateral_into(const std::vector<float> &src, std::vector<float> &dst, const HeightMap &map, float sigma_r) {
    const int w = int(map.width);
    const int h = int(map.height);
    const float inv_sr2 = 1.0f / (sigma_r * sigma_r);
    Reader read(src, map);
    for (int y = 0; y < h; y++) {
        const size_t row = size_t(y) * map.width;
        for (int x = 0; x < w; x++) {
            float center = src[row + size_t(x)];
            float sum = 0.0f;
            float wsum = 0.0f;
            for (int dy = -1; dy <= 1; dy++) {
                const float wy = float(2 - std::abs(dy));
                for (int dx = -1; dx <= 1; dx++) {
                    float v = read.at(x + dx, y + dy);
                    float d = v - center;
                    float weight = wy * float(2 - std::abs(dx)) / (1.0f + d * d * inv_sr2);
                    sum += v * weight;
                    wsum += weight;
                }
            }
            dst[row + size_t(x)] = sum / wsum;
        }
    }
}

// Computes 5th..95th percentile (p_lo, inv_span) from a 256-bin luma histogram with a minimum span floor.
void histogram_range(const uint32_t hist[256], size_t count, float min_span, float &p_lo, float &inv_span) {
    if (count == 0) {
        p_lo = 0.0f;
        inv_span = 1.0f;
        return;
    }
    const size_t lo_target = count / 20;
    const size_t hi_target = count - 1 - count / 20;
    size_t acc = 0;
    int b_lo = 0, b_hi = 255;
    bool got_lo = false;
    for (int i = 0; i < 256; i++) {
        acc += hist[i];
        if (!got_lo && acc > lo_target) {
            b_lo = i;
            got_lo = true;
        }
        if (acc > hi_target) {
            b_hi = i;
            break;
        }
    }
    p_lo = float(b_lo) / 255.0f;
    float span = float(b_hi - b_lo) / 255.0f;
    inv_span = 1.0f / std::max(span, min_span);
}

// Robust per-texture contrast normalization using a 256-bin stack histogram (5th to 95th percentile).
// Lifts dark, narrow-range 4-bit PS2 textures onto a consistent [0, 1] relief scale without amplifying flat surfaces.
void normalize_contrast(std::vector<float> &luma) {
    uint32_t hist[256] = {};
    for (float v : luma) {
        int bin = std::clamp(int(std::lround(v * 255.0f)), 0, 255);
        hist[bin]++;
    }
    float p_lo = 0.0f, inv_span = 1.0f;
    histogram_range(hist, luma.size(), 0.25f, p_lo, inv_span);
    for (float &v : luma) {
        v = std::clamp((v - p_lo) * inv_span, 0.0f, 1.0f);
    }
}

} // namespace

std::vector<uint32_t> normal_map_from(std::span<const uint32_t> texels, const HeightMap &map, float strength,
                                      const MaterialAdjust &adjust) {
    const size_t count = size_t(map.width) * map.height;
    if (count == 0 || texels.size() < count) {
        return {};
    }

    // Normalized brightness in [0, 1] so dark low-contrast textures produce consistent relief and roughness
    std::vector<float> luma(count);
    std::transform(texels.begin(), texels.begin() + std::ptrdiff_t(count), luma.begin(), brightness);
    normalize_contrast(luma);

    std::vector<float> scratch(count), clean(count), mid(count), broad(count), base_low(count);

    // High-frequency micro-grain energy (smoothed |luma - blur1(luma)|) for roughness derivation
    blur_into(luma, scratch, mid, map, 1);
    bilateral_into(luma, clean, map, 0.18f);
    for (size_t i = 0; i < count; i++) {
        luma[i] = std::abs(luma[i] - mid[i]);
    }
    blur_into(luma, scratch, luma, map, 1); // luma now holds smoothed micro-grain energy

    // Multi-scale pyramid from edge-preserved clean height:
    //   clean:    crisp 1-3 px edges (mortar joints, wood seams, stone bevels)
    //   mid:      2-4 px relief
    //   broad:    6-10 px rock/brick bodies
    //   base_low: 16-24 px low-frequency trend (albedo grime, moss patches, painted shading)
    blur_into(clean, scratch, mid, map, 1);
    blur_into(mid, scratch, broad, map, 2);
    blur_into(broad, scratch, broad, map, 4);
    blur_into(broad, scratch, base_low, map, 8);

    // Detrended band-pass height in-place into mid, plus recessed-seam chamfering so dark plank joints, cracks,
    // knotholes, and stone mortar lines roll smoothly over 3-4 texels instead of cancelling out under mipmapping.
    const float carve = std::clamp(adjust.seam_carve, 0.0f, 2.0f);
    std::vector<float> seam_buf, bevel_buf;
    if (carve > 0.0f) {
        seam_buf.resize(count);
        bevel_buf.resize(count);
        for (size_t i = 0; i < count; i++) {
            float s = std::max(0.0f, broad[i] - clean[i]);
            seam_buf[i] = s * std::pow(s, 0.15f);
        }
        blur_into(seam_buf, scratch, bevel_buf, map, 1);
        blur_into(bevel_buf, scratch, bevel_buf, map, 2);
    }
    for (size_t i = 0; i < count; i++) {
        float h_val = 0.48f * clean[i] + 0.37f * mid[i] + 0.15f * broad[i] - 0.65f * base_low[i];
        if (carve > 0.0f) {
            h_val -= carve * (0.95f * seam_buf[i] + 0.75f * bevel_buf[i]);
        }
        mid[i] = h_val;
    }

    Reader h(mid, map);
    std::vector<uint32_t> out(count);
    for (int y = 0; y < int(map.height); y++) {
        for (int x = 0; x < int(map.width); x++) {
            const size_t idx = size_t(y) * map.width + size_t(x);
            // Scharr 3x3 gradient: better rotational isotropy than Sobel for diagonal stone edges
            float du = (3.0f * (h.at(x + 1, y - 1) - h.at(x - 1, y - 1)) +
                        10.0f * (h.at(x + 1, y) - h.at(x - 1, y)) +
                        3.0f * (h.at(x + 1, y + 1) - h.at(x - 1, y + 1))) / 32.0f;
            float dv = (3.0f * (h.at(x - 1, y + 1) - h.at(x - 1, y - 1)) +
                        10.0f * (h.at(x, y + 1) - h.at(x, y - 1)) +
                        3.0f * (h.at(x + 1, y + 1) - h.at(x + 1, y - 1))) / 32.0f;

            // Soft-knee saturation calibrated for normalized [0, 1] heights so 100% strength sits in a clean
            // relief range without collapsing isolated spikes into harsh pits
            float sx = -du * strength * 0.84f;
            float sy = -dv * strength * 0.84f;
            float smag = std::sqrt(sx * sx + sy * sy);
            if (smag > 0.0f) {
                float soft = smag / (1.0f + 0.28f * smag);
                float ratio = soft / smag;
                sx *= ratio;
                sy *= ratio;
            }

            float cavity = clean[idx] - broad[idx];
            float grain = luma[idx];
            float slope = std::sqrt(du * du + dv * dv);
            float chroma = colour_chroma(texels[idx]);
            float tex_luma = brightness(texels[idx]);

            // Recessed cavities, noisy grain, steep micro-slopes, and saturated organic colours are rougher;
            // smooth raised neutral surfaces are smoother.
            float roughness =
                std::clamp(0.62f - 0.55f * cavity + 1.15f * grain + 0.18f * std::min(slope, 1.0f) + 0.16f * chroma,
                           0.18f, 0.98f);
            if (adjust.roughness_bias != 0.0f) {
                roughness = std::clamp(roughness + adjust.roughness_bias, 0.06f, 0.99f);
            }

            // Specular reflectance (0.5 ~= standard dielectric F0 0.04): occluded in crevices, slightly lifted on
            // raised neutral ridges, subdued on saturated matte materials.
            float cavity_occ = std::clamp(1.0f + 1.65f * cavity, 0.15f, 1.35f);
            float neutral = 1.0f - 0.50f * chroma;
            float luma_lift = 0.85f + 0.30f * tex_luma;
            float specular = std::clamp(0.50f * cavity_occ * neutral * luma_lift, 0.04f, 1.0f);
            if (adjust.specular_scale != 1.0f) {
                specular = std::clamp(specular * adjust.specular_scale, 0.0f, 1.0f);
            }

            out[idx] = encode(sx, sy, roughness, specular);
        }
    }
    return out;
}

std::vector<uint32_t> normal_map_from_masked(std::span<const uint32_t> texels, std::span<const uint8_t> metal_mask,
                                             const HeightMap &map, float strength, const MaterialAdjust &adjust) {
    const size_t count = size_t(map.width) * map.height;
    if (count == 0 || texels.size() < count || metal_mask.size() < count) {
        return {};
    }

    // Separate histograms for dielectric (mask < 128) and metallic (mask >= 128) regions so dark iron detail
    // (painted rivets, hammered pitting, worn strap edges) is not crushed by brighter wood/stone/leather.
    std::vector<float> raw_luma(count);
    uint32_t hist_d[256] = {}, hist_m[256] = {};
    size_t count_d = 0, count_m = 0;
    for (size_t i = 0; i < count; i++) {
        float v = brightness(texels[i]);
        raw_luma[i] = v;
        int bin = std::clamp(int(std::lround(v * 255.0f)), 0, 255);
        if (metal_mask[i] >= 128u) {
            hist_m[bin]++;
            count_m++;
        } else {
            hist_d[bin]++;
            count_d++;
        }
    }
    float d_lo = 0.0f, d_inv = 1.0f, m_lo = 0.0f, m_inv = 1.0f;
    histogram_range(hist_d, count_d, 0.22f, d_lo, d_inv);
    histogram_range(hist_m, count_m, 0.10f, m_lo, m_inv);

    // Build region-isolated luma buffers (neutral fill outside each region prevents cross-boundary filter bleed)
    std::vector<float> d_luma(count), m_luma(count);
    for (size_t i = 0; i < count; i++) {
        float m = float(metal_mask[i]) / 255.0f;
        float dn = std::clamp((raw_luma[i] - d_lo) * d_inv, 0.0f, 1.0f);
        float mn = std::clamp((raw_luma[i] - m_lo) * m_inv, 0.0f, 1.0f);
        d_luma[i] = dn * (1.0f - m) + 0.50f * m;
        m_luma[i] = mn * m + 0.45f * (1.0f - m);
    }

    std::vector<float> scratch(count), d_clean(count), d_mid(count), d_broad(count), d_base(count);
    std::vector<float> d_grain(count);

    // Dielectric branch: tighter bilateral range and higher crisp-detail weight so fine wood grain, stave seams, and
    // stone pores keep sharp diffuse normal relief without amplifying broad painted stains.
    blur_into(d_luma, scratch, d_mid, map, 1);
    bilateral_into(d_luma, d_clean, map, 0.17f);
    for (size_t i = 0; i < count; i++) {
        d_grain[i] = std::abs(d_luma[i] - d_mid[i]);
    }
    blur_into(d_grain, scratch, d_grain, map, 1);
    blur_into(d_clean, scratch, d_mid, map, 1);
    blur_into(d_mid, scratch, d_broad, map, 2);
    blur_into(d_broad, scratch, d_broad, map, 4);
    blur_into(d_broad, scratch, d_base, map, 8);

    // Metallic branch: lighter smoothing so authentic irregular rivets, hammer marks, and rust pits stay crisp
    std::vector<float> m_clean(count), m_mid(count), m_broad(count), m_grain(count);
    blur_into(m_luma, scratch, m_mid, map, 1);
    bilateral_into(m_luma, m_clean, map, 0.28f);
    for (size_t i = 0; i < count; i++) {
        m_grain[i] = std::abs(m_luma[i] - m_mid[i]);
    }
    blur_into(m_grain, scratch, m_grain, map, 1);
    blur_into(m_clean, scratch, m_mid, map, 1);
    blur_into(m_mid, scratch, m_broad, map, 3);

    // Combined height field: dielectric relief + proud metal step (+0.50 * m) + texture-derived rough metal relief
    std::vector<float> height(count);
    for (size_t i = 0; i < count; i++) {
        float m = float(metal_mask[i]) / 255.0f;
        float hd = 0.50f * d_clean[i] + 0.35f * d_mid[i] + 0.15f * d_broad[i] - 0.65f * d_base[i];
        float hm = 0.50f + 0.58f * m_clean[i] + 0.42f * m_mid[i] - 0.35f * m_broad[i];
        height[i] = hd * (1.0f - m) + hm * m;
    }

    Reader h(height, map);
    std::vector<uint32_t> out(count);
    for (int y = 0; y < int(map.height); y++) {
        for (int x = 0; x < int(map.width); x++) {
            const size_t idx = size_t(y) * map.width + size_t(x);
            float du = (3.0f * (h.at(x + 1, y - 1) - h.at(x - 1, y - 1)) +
                        10.0f * (h.at(x + 1, y) - h.at(x - 1, y)) +
                        3.0f * (h.at(x + 1, y + 1) - h.at(x - 1, y + 1))) / 32.0f;
            float dv = (3.0f * (h.at(x - 1, y + 1) - h.at(x - 1, y - 1)) +
                        10.0f * (h.at(x, y + 1) - h.at(x, y - 1)) +
                        3.0f * (h.at(x + 1, y + 1) - h.at(x + 1, y - 1))) / 32.0f;

            float m = float(metal_mask[idx]) / 255.0f;
            float slope_gain = 0.88f * (1.0f - m) + 0.78f * m;
            float sx = -du * strength * slope_gain;
            float sy = -dv * strength * slope_gain;
            float smag = std::sqrt(sx * sx + sy * sy);
            if (smag > 0.0f) {
                float soft = smag / (1.0f + 0.28f * smag);
                float ratio = soft / smag;
                sx *= ratio;
                sy *= ratio;
            }

            float slope = std::sqrt(du * du + dv * dv);
            float chroma = colour_chroma(texels[idx]);

            // Dielectric: weathered wood/stone/leather (satin raised fibers ~0.50..0.66, matte recessed seams ~0.85..0.96)
            float d_cav = d_clean[idx] - d_broad[idx];
            float r_d = std::clamp(0.58f - 0.48f * d_cav + 1.05f * d_grain[idx] + 0.16f * std::min(slope, 1.0f) +
                                       0.12f * chroma,
                                   0.24f, 0.96f);

            // Metallic: old, rough forged iron (matte pitted/rusted crevices ~0.62..0.72, worn hammer ridges & painted
            // rivets ~0.34..0.44 — grounded dark wrought iron rather than clean polished chrome)
            float r_m = std::clamp(0.52f - 0.28f * (m_clean[idx] - 0.45f) + 0.42f * m_grain[idx] +
                                       0.12f * std::min(slope, 1.0f),
                                   0.32f, 0.74f);

            float roughness = r_d * (1.0f - m) + r_m * m;
            if (adjust.roughness_bias != 0.0f) {
                roughness = std::clamp(roughness + adjust.roughness_bias, 0.06f, 0.99f);
            }
            out[idx] = encode(sx, sy, roughness, m);
        }
    }
    return out;
}

void normal_map_apply_adjust(std::span<uint32_t> packed, const MaterialAdjust &adjust, bool alpha_is_metallic) {
    if (adjust.roughness_bias == 0.0f && (alpha_is_metallic || adjust.specular_scale == 1.0f)) {
        return;
    }
    for (uint32_t &c : packed) {
        uint32_t r = (c >> 16) & 0xFFu;
        uint32_t a = (c >> 24) & 0xFFu;
        if (adjust.roughness_bias != 0.0f) {
            float rf = std::clamp(float(r) / 255.0f + adjust.roughness_bias, 0.06f, 0.99f);
            r = uint32_t(std::clamp(std::lround(rf * 255.0f), 0L, 255L));
        }
        if (!alpha_is_metallic && adjust.specular_scale != 1.0f) {
            float af = std::clamp(float(a) / 255.0f * adjust.specular_scale, 0.0f, 1.0f);
            a = uint32_t(std::clamp(std::lround(af * 255.0f), 0L, 255L));
        }
        c = (c & 0x0000FFFFu) | (r << 16) | (a << 24);
    }
}

std::vector<uint32_t> normal_map_halved(std::span<const uint32_t> normals, uint32_t width, uint32_t height) {
    if (width == 0 || height == 0 || normals.size() < size_t(width) * height) {
        return {};
    }
    uint32_t w = std::max(width / 2, 1u), h = std::max(height / 2, 1u);
    std::vector<uint32_t> out(size_t(w) * h);
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            float sx = 0.0f, sy = 0.0f;
            float ax = 0.0f, ay = 0.0f, az = 0.0f;
            float r2_sum = 0.0f, spec_sum = 0.0f;
            for (uint32_t i = 0; i < 4; i++) {
                uint32_t from_x = std::min(x * 2 + (i & 1), width - 1), from_y = std::min(y * 2 + (i >> 1), height - 1);
                uint32_t c = normals[size_t(from_y) * width + from_x];
                float nx = (float(c & 0xFF) - 128.0f) / 127.0f;
                float ny = (float((c >> 8) & 0xFF) - 128.0f) / 127.0f;
                float nz = std::sqrt(std::max(1.0f - nx * nx - ny * ny, 1.0f / (255.0f * 255.0f)));
                sx += nx / nz;
                sy += ny / nz;
                ax += nx;
                ay += ny;
                az += nz;
                float r = float((c >> 16) & 0xFF) / 255.0f;
                r2_sum += r * r;
                spec_sum += float((c >> 24) & 0xFF) / 255.0f;
            }
            ax *= 0.25f;
            ay *= 0.25f;
            az *= 0.25f;
            // Sub-texel normal variance (1 - |E[n]|^2) widens roughness so distant bumps do not shimmer
            float var_n = std::max(0.0f, 1.0f - (ax * ax + ay * ay + az * az));
            float roughness = std::sqrt(std::clamp(r2_sum * 0.25f + 0.5f * var_n, 0.0f, 1.0f));
            out[size_t(y) * w + x] = encode(sx * 0.25f, sy * 0.25f, roughness, spec_sum * 0.25f);
        }
    }
    return out;
}

} // namespace scn
