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

// Robust per-texture contrast normalization using a 256-bin stack histogram (5th to 95th percentile).
// Lifts dark, narrow-range 4-bit PS2 textures onto a consistent [0, 1] relief scale without amplifying flat surfaces.
void normalize_contrast(std::vector<float> &luma) {
    uint32_t hist[256] = {};
    for (float v : luma) {
        int bin = std::clamp(int(std::lround(v * 255.0f)), 0, 255);
        hist[bin]++;
    }
    const size_t count = luma.size();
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
    float p_lo = float(b_lo) / 255.0f;
    float span = float(b_hi - b_lo) / 255.0f;
    // Floor the denominator so nearly flat surfaces are not stretched into noisy relief
    float inv_span = 1.0f / std::max(span, 0.25f);
    for (float &v : luma) {
        v = std::clamp((v - p_lo) * inv_span, 0.0f, 1.0f);
    }
}

} // namespace

std::vector<uint32_t> normal_map_from(std::span<const uint32_t> texels, const HeightMap &map, float strength) {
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
    bilateral_into(luma, clean, map, 0.24f);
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

    // Detrended band-pass height in-place into mid: emphasizes 2-6 px masonry/stone relief while suppressing
    // both 1 px palette grit and broad dark albedo stains that would otherwise read as deep craters.
    for (size_t i = 0; i < count; i++) {
        mid[i] = 0.30f * clean[i] + 0.50f * mid[i] + 0.20f * broad[i] - 0.70f * base_low[i];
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
            float sx = -du * strength * 0.72f;
            float sy = -dv * strength * 0.72f;
            float smag = std::sqrt(sx * sx + sy * sy);
            if (smag > 0.0f) {
                float soft = smag / (1.0f + 0.30f * smag);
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

            // Specular reflectance (0.5 ~= standard dielectric F0 0.04): occluded in crevices, slightly lifted on
            // raised neutral ridges, subdued on saturated matte materials.
            float cavity_occ = std::clamp(1.0f + 1.65f * cavity, 0.15f, 1.35f);
            float neutral = 1.0f - 0.50f * chroma;
            float luma_lift = 0.85f + 0.30f * tex_luma;
            float specular = std::clamp(0.50f * cavity_occ * neutral * luma_lift, 0.04f, 1.0f);

            out[idx] = encode(sx, sy, roughness, specular);
        }
    }
    return out;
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
