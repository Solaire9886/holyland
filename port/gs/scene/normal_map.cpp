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
    Reader(std::span<const float> values, const HeightMap &map) : values_(values), map_(map) {}

    float at(int x, int y) const {
        return values_[size_t(inside(y, int(map_.height), map_.down)) * map_.width +
                       size_t(inside(x, int(map_.width), map_.across))];
    }

private:
    std::span<const float> values_;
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
// Safe when src.data() == dst.data() because horizontal reads src into scratch and vertical reads scratch into dst.
void blur_into(std::span<const float> src, std::span<float> scratch, std::span<float> dst, const HeightMap &map,
               int step) {
    const int w = int(map.width);
    const int h = int(map.height);
    const bool h_interior = w > 2 * step;
    for (int y = 0; y < h; y++) {
        const float *srow = src.data() + size_t(y) * size_t(w);
        float *drow = scratch.data() + size_t(y) * size_t(w);
        if (h_interior) {
            for (int x = 0; x < step; x++) {
                drow[x] = (srow[inside(x - step, w, map.across)] + 2.0f * srow[x] + srow[x + step]) * 0.25f;
            }
            for (int x = step; x < w - step; x++) {
                drow[x] = (srow[x - step] + 2.0f * srow[x] + srow[x + step]) * 0.25f;
            }
            for (int x = w - step; x < w; x++) {
                drow[x] = (srow[x - step] + 2.0f * srow[x] + srow[inside(x + step, w, map.across)]) * 0.25f;
            }
        } else {
            for (int x = 0; x < w; x++) {
                drow[x] = (srow[inside(x - step, w, map.across)] + 2.0f * srow[x] +
                           srow[inside(x + step, w, map.across)]) *
                          0.25f;
            }
        }
    }
    for (int y = 0; y < h; y++) {
        const float *ru = scratch.data() + size_t(inside(y - step, h, map.down)) * size_t(w);
        const float *rc = scratch.data() + size_t(y) * size_t(w);
        const float *rd = scratch.data() + size_t(inside(y + step, h, map.down)) * size_t(w);
        float *out = dst.data() + size_t(y) * size_t(w);
        for (int x = 0; x < w; x++) {
            out[x] = (ru[x] + 2.0f * rc[x] + rd[x]) * 0.25f;
        }
    }
}

// 3x3 edge-preserving bilateral denoise (rational Cauchy range weight): smooths 4-bit palette dithering inside flat
// regions while preserving crisp masonry joints, wood seams, and stone edges.
void bilateral_into(std::span<const float> src, std::span<float> dst, const HeightMap &map, float sigma_r) {
    const int w = int(map.width);
    const int h = int(map.height);
    const float inv_sr2 = 1.0f / (sigma_r * sigma_r);
    for (int y = 0; y < h; y++) {
        const float *ru = src.data() + size_t(inside(y - 1, h, map.down)) * size_t(w);
        const float *rc = src.data() + size_t(y) * size_t(w);
        const float *rd = src.data() + size_t(inside(y + 1, h, map.down)) * size_t(w);
        float *out = dst.data() + size_t(y) * size_t(w);
        auto eval_at = [&](int x, int xl, int xr) {
            const float c = rc[x];
            auto tap = [&](float v, float sw, float &s, float &ws) {
                float d = v - c;
                float weight = sw / (1.0f + d * d * inv_sr2);
                s += v * weight;
                ws += weight;
            };
            float sum = c * 4.0f;
            float wsum = 4.0f;
            tap(ru[xl], 1.0f, sum, wsum);
            tap(ru[x], 2.0f, sum, wsum);
            tap(ru[xr], 1.0f, sum, wsum);
            tap(rc[xl], 2.0f, sum, wsum);
            tap(rc[xr], 2.0f, sum, wsum);
            tap(rd[xl], 1.0f, sum, wsum);
            tap(rd[x], 2.0f, sum, wsum);
            tap(rd[xr], 1.0f, sum, wsum);
            out[x] = sum / wsum;
        };
        if (w >= 3) {
            eval_at(0, inside(-1, w, map.across), 1);
            for (int x = 1; x < w - 1; x++) {
                eval_at(x, x - 1, x + 1);
            }
            eval_at(w - 1, w - 2, inside(w, w, map.across));
        } else {
            for (int x = 0; x < w; x++) {
                eval_at(x, inside(x - 1, w, map.across), inside(x + 1, w, map.across));
            }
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
// Ignores transparent cutout texels (PS2 GS alpha < 0x40) when enough opaque texels exist so black cutout
// backgrounds do not compress contrast. Lifts dark, narrow-range 4-bit PS2 textures onto a consistent [0, 1] scale.
void normalize_contrast(std::span<float> luma, std::span<const uint32_t> texels) {
    uint32_t hist_opaque[256] = {}, hist_all[256] = {};
    size_t opaque_count = 0;
    for (size_t i = 0; i < luma.size(); i++) {
        int bin = std::clamp(int(std::lround(luma[i] * 255.0f)), 0, 255);
        hist_all[bin]++;
        if (((texels[i] >> 24) & 0xFFu) >= 0x40u) {
            hist_opaque[bin]++;
            opaque_count++;
        }
    }
    float p_lo = 0.0f, inv_span = 1.0f;
    if (opaque_count >= 16) {
        histogram_range(hist_opaque, opaque_count, 0.25f, p_lo, inv_span);
    } else {
        histogram_range(hist_all, luma.size(), 0.25f, p_lo, inv_span);
    }
    for (float &v : luma) {
        v = std::clamp((v - p_lo) * inv_span, 0.0f, 1.0f);
    }
}

// Extracts deep recessed seams (broad - clean above a noise floor so isolated 4-bit speckles do not carve into pits)
// and blurs them across 3-4 texels into a smooth bevel.
constexpr float kSeamNoiseFloor = 0.12f;

void build_seam_bevel(std::span<const float> clean, std::span<const float> broad, std::span<float> scratch,
                      std::span<float> seam_buf, std::span<float> bevel_buf, const HeightMap &map) {
    const size_t count = clean.size();
    for (size_t i = 0; i < count; i++) {
        float diff = broad[i] - clean[i];
        float s = diff > kSeamNoiseFloor ? (diff - kSeamNoiseFloor) / (1.0f - kSeamNoiseFloor) : 0.0f;
        seam_buf[i] = s * std::pow(s, 0.15f);
    }
    blur_into(seam_buf, scratch, bevel_buf, map, 1);
    blur_into(bevel_buf, scratch, bevel_buf, map, 2);
}

// 9-tap 4-orientation (0, 45, 90, 135 deg) line-averaged valley and ridge detector.
// Averaging 9 texels along each line suppresses random 4-bit speckles by ~3x while preserving continuous dark mortar
// joints (including diagonal/curved flagstones) and thin bright brick-edge highlight lips. Gated by along-line
// standard deviation (single-pass E[x^2] - E[x]^2) and local grain so isotropic speckled rock/dirt remains smooth.
void detect_line_valleys_ridges(std::span<const float> clean, std::span<const float> grain_loc, std::span<float> lmean,
                                std::span<float> lvar, std::span<float> out_val, std::span<float> out_rid,
                                const HeightMap &map) {
    const int w = int(map.width);
    const int h = int(map.height);
    std::fill(out_val.begin(), out_val.end(), 0.0f);
    std::fill(out_rid.begin(), out_rid.end(), 0.0f);

    static constexpr int kDirs[4][2] = {{1, 0}, {0, 1}, {1, 1}, {1, -1}};
    const bool interior_ok = w >= 9 && h >= 9;
    constexpr float kInv9 = 1.0f / 9.0f;
    constexpr float kInv3 = 1.0f / 3.0f;

    for (const auto &dir : kDirs) {
        const int dx = dir[0], dy = dir[1];
        const int px = -dy, py = dx;
        const ptrdiff_t step = ptrdiff_t(dy) * w + dx;
        const ptrdiff_t pstep = ptrdiff_t(py) * w + px;

        // Pass 1: single-pass 9-tap mean and stddev along (dx, dy)
        auto pass1_border = [&](int x, int y) {
            const size_t idx = size_t(y) * size_t(w) + size_t(x);
            float sum = 0.0f, sum2 = 0.0f;
            for (int k = -4; k <= 4; k++) {
                float v = clean[size_t(inside(y + k * dy, h, map.down)) * size_t(w) +
                                size_t(inside(x + k * dx, w, map.across))];
                sum += v;
                sum2 += v * v;
            }
            const float m = sum * kInv9;
            lmean[idx] = m;
            lvar[idx] = std::sqrt(std::max(0.0f, sum2 * kInv9 - m * m));
        };

        for (int y = 0; y < h; y++) {
            if (interior_ok && y >= 4 && y < h - 4) {
                for (int x = 0; x < 4; x++) {
                    pass1_border(x, y);
                }
                const size_t row = size_t(y) * size_t(w);
                const float *cptr = clean.data() + row;
                float *mptr = lmean.data() + row;
                float *vptr = lvar.data() + row;
                for (int x = 4; x < w - 4; x++) {
                    const float *p = cptr + x;
                    const float s0 = p[-4 * step], s1 = p[-3 * step], s2 = p[-2 * step], s3 = p[-step], s4 = p[0];
                    const float s5 = p[step], s6 = p[2 * step], s7 = p[3 * step], s8 = p[4 * step];
                    const float sum = (s0 + s1 + s2) + (s3 + s4 + s5) + (s6 + s7 + s8);
                    const float sum2 = (s0 * s0 + s1 * s1 + s2 * s2) + (s3 * s3 + s4 * s4 + s5 * s5) +
                                       (s6 * s6 + s7 * s7 + s8 * s8);
                    const float m = sum * kInv9;
                    mptr[x] = m;
                    vptr[x] = std::sqrt(std::max(0.0f, sum2 * kInv9 - m * m));
                }
                for (int x = w - 4; x < w; x++) {
                    pass1_border(x, y);
                }
            } else {
                for (int x = 0; x < w; x++) {
                    pass1_border(x, y);
                }
            }
        }

        // Pass 2: compare line mean against perpendicular flanks (+/- 2..4 px), gated by along-line consistency
        auto eval_line = [&](size_t idx, float fl_l, float fl_r) {
            const float lm = lmean[idx];
            const float lv = lvar[idx];
            const float a = clean[idx];
            const float fl_avg = 0.5f * (fl_l + fl_r);
            const float thr = 0.060f + 0.72f * grain_loc[idx];

            // MAD ~= 0.8 * stddev, so 0.68 * stddev requires strong directional coherence along the 9-tap line,
            // keeping structured masonry joints/wood seams sharp without inflating mottled rock/moss blotches
            const float v_line = std::max(0.0f, std::min(fl_l, fl_r) - lm);
            if (v_line > thr) {
                const float v_here = std::max(0.0f, fl_avg - a);
                const float v_raw = std::sqrt(v_line * v_here);
                if (v_raw > thr) {
                    const float cons_v = std::clamp((v_line - 0.68f * lv) / (v_line + 0.02f), 0.0f, 1.0f);
                    const float v = (v_raw - thr) * cons_v;
                    if (v > out_val[idx]) {
                        out_val[idx] = v;
                    }
                }
            }

            const float r_sym = std::max(0.0f, lm - std::max(fl_l, fl_r));
            const float r_asym = std::max(0.0f, lm - fl_avg) * 0.65f;
            const float r_comb = std::max(r_sym, r_asym);
            if (r_comb > thr) {
                const float r_here = std::max(0.0f, a - fl_avg);
                const float r_raw = std::sqrt(r_comb * r_here);
                if (r_raw > thr) {
                    const float cons_r = std::clamp((r_comb - 0.68f * lv) / (r_comb + 0.02f), 0.0f, 1.0f);
                    const float r = (r_raw - thr) * cons_r;
                    if (r > out_rid[idx]) {
                        out_rid[idx] = r;
                    }
                }
            }
        };

        auto pass2_border = [&](int x, int y) {
            float fl_l = 0.0f, fl_r = 0.0f;
            for (int k = 2; k <= 4; k++) {
                fl_l += lmean[size_t(inside(y - k * py, h, map.down)) * size_t(w) +
                              size_t(inside(x - k * px, w, map.across))];
                fl_r += lmean[size_t(inside(y + k * py, h, map.down)) * size_t(w) +
                              size_t(inside(x + k * px, w, map.across))];
            }
            eval_line(size_t(y) * size_t(w) + size_t(x), fl_l * kInv3, fl_r * kInv3);
        };

        for (int y = 0; y < h; y++) {
            if (interior_ok && y >= 4 && y < h - 4) {
                for (int x = 0; x < 4; x++) {
                    pass2_border(x, y);
                }
                const size_t row = size_t(y) * size_t(w);
                const float *mptr = lmean.data() + row;
                for (int x = 4; x < w - 4; x++) {
                    const float *p = mptr + x;
                    const float fl_l = (p[-2 * pstep] + p[-3 * pstep] + p[-4 * pstep]) * kInv3;
                    const float fl_r = (p[2 * pstep] + p[3 * pstep] + p[4 * pstep]) * kInv3;
                    eval_line(row + size_t(x), fl_l, fl_r);
                }
                for (int x = w - 4; x < w; x++) {
                    pass2_border(x, y);
                }
            } else {
                for (int x = 0; x < w; x++) {
                    pass2_border(x, y);
                }
            }
        }
    }
}

} // namespace

std::vector<uint32_t> normal_map_from(std::span<const uint32_t> texels, const HeightMap &map, float strength,
                                      const MaterialAdjust &adjust) {
    const size_t count = size_t(map.width) * map.height;
    if (count == 0 || texels.size() < count) {
        return {};
    }

    // Single contiguous scratch arena (10 slices, 1 heap allocation, 0 retained memory)
    std::vector<float> arena(count * 10);
    auto slice = [&](size_t slot) { return std::span<float>(arena.data() + slot * count, count); };
    auto luma = slice(0);
    auto scratch = slice(1);
    auto clean = slice(2);
    auto mid = slice(3);
    auto broad = slice(4);
    auto base_low = slice(5);
    auto grain_loc = slice(6);
    auto val_buf = slice(7);
    auto rid_buf = slice(8);
    auto aux_buf = slice(9);

    // Normalized brightness in [0, 1] so dark low-contrast textures produce consistent relief and roughness
    std::transform(texels.begin(), texels.begin() + std::ptrdiff_t(count), luma.begin(), brightness);
    normalize_contrast(luma, texels);

    // Measure 1-px micro-grain energy first so bilateral denoising and height weighting adapt to texture noise:
    // smooth 8-bit textures (e.g. fine reptile scales) preserve crisp 2-4 px detail, while noisy 4-bit rock/dirt
    // gets stronger smoothing to avoid pumice pitting.
    blur_into(luma, scratch, mid, map, 1);
    double g1_sum = 0.0;
    for (size_t i = 0; i < count; i++) {
        float g = std::abs(luma[i] - mid[i]);
        aux_buf[i] = g;
        g1_sum += g;
    }
    const float g1_mean = float(g1_sum / double(count));
    const float sigma_r = std::clamp(0.14f + 1.25f * g1_mean, 0.16f, 0.28f);

    bilateral_into(luma, clean, map, sigma_r);
    blur_into(aux_buf, scratch, luma, map, 1);       // luma now holds smoothed micro-grain for roughness
    blur_into(luma, scratch, grain_loc, map, 2);     // wider local grain field for adaptive noise gating

    // Multi-scale pyramid from edge-preserved clean height:
    //   clean:    crisp 1-3 px edges (mortar joints, wood seams, stone bevels, scales)
    //   mid:      2-4 px relief
    //   broad:    6-10 px rock/brick bodies
    //   base_low: 16-24 px low-frequency trend (albedo grime, moss patches, painted shading)
    blur_into(clean, scratch, mid, map, 1);
    blur_into(mid, scratch, broad, map, 2);
    blur_into(broad, scratch, broad, map, 4);
    blur_into(broad, scratch, base_low, map, 8);

    // Directional 9-tap line-averaged valley & ridge extraction (mortar channels, plank seams, bright brick lips)
    detect_line_valleys_ridges(clean, grain_loc, aux_buf, scratch, val_buf, rid_buf, map);

    // Base adaptive height in-place into mid: keeps noisy stone-face micro-grit quiet so brick/mortar block relief
    // dominates instead of noisy surface grit, while preserving broader rock volume and smooth 8-bit scale detail
    for (size_t i = 0; i < count; i++) {
        const float g = grain_loc[i];
        const float cw = std::clamp(0.28f - 1.6f * g, 0.08f, 0.26f);
        const float bw = 0.44f;
        const float mw = 1.0f - cw - bw;
        mid[i] = cw * clean[i] + mw * mid[i] + bw * broad[i] - 0.58f * base_low[i];
    }

    // Disciplined multi-scale mortar beveling (blur 1 -> 2 -> 4 -> 8): carves clear 4-6 px brick/flagstone
    // shoulders that survive mipmapping without inflating mottled rock/pillar weathering into melted-wax blobs
    for (size_t i = 0; i < count; i++) {
        mid[i] -= 1.15f * 0.50f * val_buf[i];
    }
    blur_into(val_buf, scratch, aux_buf, map, 1);
    for (size_t i = 0; i < count; i++) {
        mid[i] -= 1.15f * 0.65f * aux_buf[i];
    }
    blur_into(aux_buf, scratch, aux_buf, map, 2);
    for (size_t i = 0; i < count; i++) {
        mid[i] -= 1.15f * 0.85f * aux_buf[i];
    }
    blur_into(aux_buf, scratch, aux_buf, map, 4);
    for (size_t i = 0; i < count; i++) {
        mid[i] -= 1.15f * 0.70f * aux_buf[i];
    }
    blur_into(aux_buf, scratch, aux_buf, map, 8);
    for (size_t i = 0; i < count; i++) {
        mid[i] -= 1.15f * 0.30f * aux_buf[i];
    }

    // Restrained multi-scale ridge beveling (blur 1 -> 2 -> 4) for bright brick-edge highlight lips (e.g. ad2c216d)
    for (size_t i = 0; i < count; i++) {
        mid[i] += 0.75f * 0.50f * rid_buf[i];
    }
    blur_into(rid_buf, scratch, aux_buf, map, 1);
    for (size_t i = 0; i < count; i++) {
        mid[i] += 0.75f * 0.65f * aux_buf[i];
    }
    blur_into(aux_buf, scratch, aux_buf, map, 2);
    for (size_t i = 0; i < count; i++) {
        mid[i] += 0.75f * 0.65f * aux_buf[i];
    }
    blur_into(aux_buf, scratch, aux_buf, map, 4);
    for (size_t i = 0; i < count; i++) {
        mid[i] += 0.75f * 0.30f * aux_buf[i];
    }

    // Optional explicit preset seam carving (e.g. wood planks, masonry presets) stacked cleanly on top
    const float carve = std::clamp(adjust.seam_carve, 0.0f, 2.0f);
    if (carve > 0.0f) {
        // Keep rid_buf intact for edge-wear roughness below; reuse grain_loc (no longer needed) + aux_buf
        build_seam_bevel(clean, broad, scratch, grain_loc, aux_buf, map);
        for (size_t i = 0; i < count; i++) {
            mid[i] -= carve * (0.95f * grain_loc[i] + 0.75f * aux_buf[i]);
        }
    }

    const int w = int(map.width);
    const int h_dim = int(map.height);
    std::vector<uint32_t> out(count);
    for (int y = 0; y < h_dim; y++) {
        const float *ru = mid.data() + size_t(inside(y - 1, h_dim, map.down)) * size_t(w);
        const float *rc = mid.data() + size_t(y) * size_t(w);
        const float *rd = mid.data() + size_t(inside(y + 1, h_dim, map.down)) * size_t(w);
        for (int x = 0; x < w; x++) {
            const int xl = x > 0 ? x - 1 : inside(-1, w, map.across);
            const int xr = x + 1 < w ? x + 1 : inside(w, w, map.across);
            const size_t idx = size_t(y) * size_t(w) + size_t(x);
            // Scharr 3x3 gradient: better rotational isotropy than Sobel for diagonal stone edges
            float du = (3.0f * (ru[xr] - ru[xl]) + 10.0f * (rc[xr] - rc[xl]) + 3.0f * (rd[xr] - rd[xl])) * (1.0f / 32.0f);
            float dv = (3.0f * (rd[xl] - ru[xl]) + 10.0f * (rd[x] - ru[x]) + 3.0f * (rd[xr] - ru[xr])) * (1.0f / 32.0f);

            // Soft-knee saturation calibrated for normalized [0, 1] heights so 100% strength gives chiseled masonry
            // relief without turning weathered pillars or rough cliffs into over-cranked glossy blobs
            float sx = -du * strength * 0.76f;
            float sy = -dv * strength * 0.76f;
            float smag = std::sqrt(sx * sx + sy * sy);
            if (smag > 0.0f) {
                float soft = smag / (1.0f + 0.28f * smag);
                float ratio = soft / smag;
                sx *= ratio;
                sy *= ratio;
            }

            float cavity = clean[idx] - broad[idx];
            float valley = val_buf[idx];
            float ridge = rid_buf[idx];
            float grain = luma[idx];
            float chroma = colour_chroma(texels[idx]);
            float tex_luma = brightness(texels[idx]);

            // Default dry-stone baseline roughness (0.70..0.98 faces/mortar, ~0.58 on worn raised lips): keeps dry
            // outdoor limestone, cliffs, and rust naturally matte instead of satin plastic; wet_stone/metal/scales
            // presets lower roughness explicitly via roughness_bias.
            float roughness = std::clamp(0.72f - 0.34f * cavity + 0.35f * valley - 0.14f * ridge + 0.85f * grain +
                                             0.14f * chroma,
                                         0.42f, 0.98f);
            if (adjust.roughness_bias != 0.0f) {
                roughness = std::clamp(roughness + adjust.roughness_bias, 0.06f, 0.99f);
            }

            // Specular reflectance (0.5 ~= standard dielectric F0 0.04): occluded in crevices and mortar channels,
            // gently lifted on worn brick/stone lips and raised ridges, subdued on saturated matte materials.
            float cavity_occ = std::clamp(1.0f + 1.65f * cavity, 0.15f, 1.35f) *
                               std::clamp(1.0f - 1.35f * valley, 0.14f, 1.0f) *
                               std::clamp(1.0f + 0.65f * ridge, 1.0f, 1.30f);
            float neutral = 1.0f - 0.48f * chroma;
            float luma_lift = 0.86f + 0.28f * tex_luma;
            float specular = std::clamp(0.52f * cavity_occ * neutral * luma_lift, 0.04f, 1.0f);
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

    // Combined height field: dielectric relief (+ optional thresholded seam carving) + proud metal step (+0.50 * m)
    // + texture-derived rough metal relief
    const float carve = std::clamp(adjust.seam_carve, 0.0f, 2.0f);
    std::vector<float> seam_buf, bevel_buf;
    if (carve > 0.0f) {
        seam_buf.resize(count);
        bevel_buf.resize(count);
        build_seam_bevel(d_clean, d_broad, scratch, seam_buf, bevel_buf, map);
    }
    std::vector<float> height(count);
    for (size_t i = 0; i < count; i++) {
        float m = float(metal_mask[i]) / 255.0f;
        float hd = 0.36f * d_clean[i] + 0.46f * d_mid[i] + 0.18f * d_broad[i] - 0.68f * d_base[i];
        if (carve > 0.0f) {
            hd -= carve * (0.95f * seam_buf[i] + 0.75f * bevel_buf[i]);
        }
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
