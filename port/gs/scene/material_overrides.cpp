#include "material_overrides.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "cJSON.h"

extern "C" {
// miniz (third_party/libchdr/deps/miniz-3.1.2), statically linked via kf4_chdr
size_t tinfl_decompress_mem_to_mem(void *out, size_t out_length, const void *source, size_t source_length, int flags);
void *tdefl_write_image_to_png_file_in_memory_ex(const void *image, int w, int h, int num_chans, size_t *len_out,
                                                 unsigned int level, int flip);
void mz_free(void *p);
}

namespace scn {
namespace {

constexpr int kTinflParseZlibHeader = 1;
constexpr size_t kPngMaxBytes = 64u << 20;
constexpr uint32_t kPngMaxDim = 4096u;
constexpr uint32_t kMaxSidecarScale = 4u;

uint32_t read_be32(const uint8_t *p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

int paeth_predictor(int a, int b, int c) {
    int p = a + b - c;
    int pa = std::abs(p - a);
    int pb = std::abs(p - b);
    int pc = std::abs(p - c);
    return (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
}

uint8_t clamp_u8(float v) {
    return uint8_t(std::clamp(std::lround(v), 0L, 255L));
}

int wrap_coord(int i, int size, Edge edge) {
    if (edge == Edge::clamp) {
        return std::clamp(i, 0, size - 1);
    }
    return ((i % size) + size) % size;
}

// Bilinearly samples a packed RGBA8 material map (renormalizing Nx/Ny slopes).
uint32_t sample_packed_bilinear(std::span<const uint32_t> src, uint32_t sw, uint32_t sh, float u, float v, Edge across,
                                Edge down) {
    float fx = u * float(sw) - 0.5f;
    float fy = v * float(sh) - 0.5f;
    int ix0 = int(std::floor(fx));
    int iy0 = int(std::floor(fy));
    float tx = fx - float(ix0);
    float ty = fy - float(iy0);
    int x0 = wrap_coord(ix0, int(sw), across);
    int x1 = wrap_coord(ix0 + 1, int(sw), across);
    int y0 = wrap_coord(iy0, int(sh), down);
    int y1 = wrap_coord(iy0 + 1, int(sh), down);

    const uint32_t c00 = src[size_t(y0) * sw + size_t(x0)];
    const uint32_t c10 = src[size_t(y0) * sw + size_t(x1)];
    const uint32_t c01 = src[size_t(y1) * sw + size_t(x0)];
    const uint32_t c11 = src[size_t(y1) * sw + size_t(x1)];

    const float w00 = (1.0f - tx) * (1.0f - ty);
    const float w10 = tx * (1.0f - ty);
    const float w01 = (1.0f - tx) * ty;
    const float w11 = tx * ty;

    auto ch = [&](int shift) -> float {
        return w00 * float((c00 >> shift) & 0xFFu) + w10 * float((c10 >> shift) & 0xFFu) +
               w01 * float((c01 >> shift) & 0xFFu) + w11 * float((c11 >> shift) & 0xFFu);
    };

    float nx = (ch(0) - 128.0f) / 127.0f;
    float ny = (ch(8) - 128.0f) / 127.0f;
    float len2 = nx * nx + ny * ny;
    if (len2 > 1.0f) {
        float inv = 1.0f / std::sqrt(len2);
        nx *= inv;
        ny *= inv;
    }
    uint32_t r = uint32_t(std::clamp(std::lround(nx * 127.0f) + 128L, 1L, 255L));
    uint32_t g = uint32_t(std::clamp(std::lround(ny * 127.0f) + 128L, 1L, 255L));
    uint32_t b = clamp_u8(ch(16));
    uint32_t a = clamp_u8(ch(24));
    return r | (g << 8) | (b << 16) | (a << 24);
}

// Bilinearly samples channel `shift` (0, 8, 16, 24) from an RGBA8 image.
uint8_t sample_channel_bilinear(std::span<const uint32_t> src, uint32_t sw, uint32_t sh, float u, float v, int shift,
                                Edge across, Edge down) {
    float fx = u * float(sw) - 0.5f;
    float fy = v * float(sh) - 0.5f;
    int ix0 = int(std::floor(fx));
    int iy0 = int(std::floor(fy));
    float tx = fx - float(ix0);
    float ty = fy - float(iy0);
    int x0 = wrap_coord(ix0, int(sw), across);
    int x1 = wrap_coord(ix0 + 1, int(sw), across);
    int y0 = wrap_coord(iy0, int(sh), down);
    int y1 = wrap_coord(iy0 + 1, int(sh), down);

    const float v00 = float((src[size_t(y0) * sw + size_t(x0)] >> shift) & 0xFFu);
    const float v10 = float((src[size_t(y0) * sw + size_t(x1)] >> shift) & 0xFFu);
    const float v01 = float((src[size_t(y1) * sw + size_t(x0)] >> shift) & 0xFFu);
    const float v11 = float((src[size_t(y1) * sw + size_t(x1)] >> shift) & 0xFFu);
    const float val = (1.0f - tx) * (1.0f - ty) * v00 + tx * (1.0f - ty) * v10 + (1.0f - tx) * ty * v01 +
                      tx * ty * v11;
    return clamp_u8(val);
}

struct LoadedImage {
    std::vector<uint32_t> rgba;
    uint32_t w = 0;
    uint32_t h = 0;
    uint32_t scale = 0;

    bool load_scaled(const std::filesystem::path &path, uint32_t base_w, uint32_t base_h) {
        if (path.empty()) {
            return false;
        }
        std::vector<uint32_t> px;
        uint32_t pw = 0, ph = 0;
        if (!material_png_read_rgba(path, px, pw, ph)) {
            return false;
        }
        if (base_w == 0 || base_h == 0 || pw % base_w != 0 || ph % base_h != 0) {
            fprintf(stderr, "[scn materials] %s: %ux%u is not an integer multiple of %ux%u\n", path.string().c_str(),
                    pw, ph, base_w, base_h);
            return false;
        }
        uint32_t sx = pw / base_w;
        uint32_t sy = ph / base_h;
        if (sx != sy || sx < 1 || sx > kMaxSidecarScale) {
            fprintf(stderr, "[scn materials] %s: scale %ux%u outside supported 1x..%ux\n", path.string().c_str(), sx, sy,
                    kMaxSidecarScale);
            return false;
        }
        rgba = std::move(px);
        w = pw;
        h = ph;
        scale = sx;
        return true;
    }
};

void parse_rule_object(const cJSON *obj, MaterialRule &rule, const char *hash_label) {
    if (!cJSON_IsObject(obj)) {
        return;
    }
    const cJSON *preset = cJSON_GetObjectItemCaseSensitive(obj, "preset");
    if (cJSON_IsString(preset) && preset->valuestring) {
        if (!material_preset_apply(preset->valuestring, rule)) {
            fprintf(stderr, "[scn materials] %s: unknown preset '%s'\n", hash_label, preset->valuestring);
        }
    }
    const cJSON *prof = cJSON_GetObjectItemCaseSensitive(obj, "profile");
    if (cJSON_IsString(prof) && prof->valuestring) {
        MaterialProfile parsed = MaterialProfile::dry_stone;
        if (material_profile_parse(prof->valuestring, parsed)) {
            rule.profile = parsed;
        } else {
            fprintf(stderr, "[scn materials] %s: unknown profile '%s'\n", hash_label, prof->valuestring);
        }
    }
    const cJSON *rb = cJSON_GetObjectItemCaseSensitive(obj, "roughness_bias");
    if (cJSON_IsNumber(rb)) {
        rule.adjust.roughness_bias = std::clamp(float(rb->valuedouble), -1.0f, 1.0f);
    }
    const cJSON *ss = cJSON_GetObjectItemCaseSensitive(obj, "specular_scale");
    if (cJSON_IsNumber(ss)) {
        rule.adjust.specular_scale = std::clamp(float(ss->valuedouble), 0.0f, 4.0f);
    }
    const cJSON *sc = cJSON_GetObjectItemCaseSensitive(obj, "seam_carve");
    if (cJSON_IsNumber(sc)) {
        rule.adjust.seam_carve = std::clamp(float(sc->valuedouble), 0.0f, 2.0f);
    }
    const cJSON *ns = cJSON_GetObjectItemCaseSensitive(obj, "normal_strength");
    if (cJSON_IsNumber(ns)) {
        rule.normal_strength = std::clamp(float(ns->valuedouble), 0.0f, 4.0f);
    }
    const cJSON *met = cJSON_GetObjectItemCaseSensitive(obj, "metallic");
    if (cJSON_IsNumber(met)) {
        rule.metallic = std::clamp(float(met->valuedouble), 0.0f, 1.0f);
    } else if (cJSON_IsBool(met)) {
        rule.metallic = cJSON_IsTrue(met) ? 1.0f : 0.0f;
    }
    const cJSON *aim = cJSON_GetObjectItemCaseSensitive(obj, "alpha_is_metallic");
    if (cJSON_IsBool(aim)) {
        rule.alpha_is_metallic = cJSON_IsTrue(aim);
    }
    const cJSON *sk = cJSON_GetObjectItemCaseSensitive(obj, "skip");
    if (cJSON_IsBool(sk)) {
        rule.skip = cJSON_IsTrue(sk);
    }
}

bool has_alpha_cutout(std::span<const uint32_t> texels, uint32_t width, uint32_t height) {
    const size_t count = size_t(width) * height;
    if (count == 0 || texels.size() < count) {
        return false;
    }
    size_t transparent = 0;
    const size_t threshold = (count * 3u + 99u) / 100u; // >= 3% transparent/cutout texels
    for (size_t i = 0; i < count; i++) {
        if (((texels[i] >> 24) & 0xFFu) < 0x40u) {
            if (++transparent >= threshold) {
                return true;
            }
        }
    }
    return false;
}

std::string &materials_dir_storage() {
    static std::string dir;
    return dir;
}

} // namespace

uint64_t material_fingerprint(std::span<const uint32_t> texels, uint32_t width, uint32_t height) {
    const size_t count = size_t(width) * height;
    if (count == 0 || texels.size() < count) {
        return 0;
    }
    uint64_t h = 0xCBF29CE484222325ull;
    constexpr uint64_t kPrime = 0x100000001B3ull;
    h = (h ^ width) * kPrime;
    h = (h ^ height) * kPrime;
    for (size_t i = 0; i < count; i++) {
        h = (h ^ texels[i]) * kPrime;
    }
    // Final SplitMix64 avalanche so high-byte differences propagate across all 64 bits
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
    h *= 0xC4CEB9FE1A85EC53ull;
    h ^= h >> 33;
    return h;
}

std::string material_fingerprint_hex(uint64_t fingerprint) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 15; i >= 0; i--) {
        out[size_t(i)] = kHex[fingerprint & 0xFu];
        fingerprint >>= 4;
    }
    return out;
}

bool material_fingerprint_parse(std::string_view hex, uint64_t &out) {
    if (hex.size() != 16) {
        return false;
    }
    uint64_t v = 0;
    for (char c : hex) {
        uint64_t d;
        if (c >= '0' && c <= '9') {
            d = uint64_t(c - '0');
        } else if (c >= 'a' && c <= 'f') {
            d = uint64_t(c - 'a' + 10);
        } else if (c >= 'A' && c <= 'F') {
            d = uint64_t(c - 'A' + 10);
        } else {
            return false;
        }
        v = (v << 4) | d;
    }
    out = v;
    return true;
}

bool material_profile_parse(std::string_view name, MaterialProfile &out) {
    if (name == "dry_stone" || name == "stone" || name == "default") {
        out = MaterialProfile::dry_stone;
        return true;
    }
    if (name == "wet_stone") {
        out = MaterialProfile::wet_stone;
        return true;
    }
    if (name == "wood") {
        out = MaterialProfile::wood;
        return true;
    }
    if (name == "metal" || name == "rusted_iron") {
        out = MaterialProfile::metal;
        return true;
    }
    if (name == "dirt" || name == "cloth" || name == "matte") {
        out = MaterialProfile::dirt;
        return true;
    }
    if (name == "scales" || name == "leather") {
        out = MaterialProfile::scales;
        return true;
    }
    return false;
}

bool material_preset_apply(std::string_view name, MaterialRule &rule) {
    if (name == "default" || name == "dry_stone") {
        rule = {};
        return true;
    }
    if (name == "dirt" || name == "cloth") {
        rule = {{0.16f, 0.0f, 0.0f}, 0.75f, 0.0f, false, false, MaterialProfile::dirt};
        return true;
    }
    if (name == "stone") {
        rule = {{0.04f, 0.85f, 0.45f}, 1.0f, 0.0f, false, false, MaterialProfile::dry_stone};
        return true;
    }
    if (name == "wet_stone") {
        rule = {{-0.24f, 1.25f, 0.45f}, 1.0f, 0.0f, false, false, MaterialProfile::wet_stone};
        return true;
    }
    if (name == "wood") {
        // Tactile weathered timber: chamfered plank joints & elongated fiber grain with warm albedo-tinted satin sheen
        rule = {{-0.06f, 0.70f, 0.85f}, 1.15f, 0.0f, false, false, MaterialProfile::wood};
        return true;
    }
    if (name == "metal") {
        rule = {{-0.26f, 1.0f, 0.20f}, 0.90f, 0.88f, false, false, MaterialProfile::metal};
        return true;
    }
    if (name == "rusted_iron") {
        // Weathered dark iron & dry oxide rust: conductor sheen on metallic parts, dead-matte Oren-Nayar on rust
        rule = {{-0.12f, 0.85f, 0.25f}, 0.95f, 0.55f, false, false, MaterialProfile::metal};
        return true;
    }
    if (name == "scales" || name == "leather") {
        rule = {{-0.16f, 0.95f, 0.35f}, 1.20f, 0.0f, false, false, MaterialProfile::scales};
        return true;
    }
    if (name == "emissive") {
        rule = {};
        rule.skip = true;
        return true;
    }
    return false;
}

bool material_png_write_rgba(const std::filesystem::path &path, std::span<const uint32_t> rgba, uint32_t width,
                             uint32_t height) {
    const size_t count = size_t(width) * height;
    if (count == 0 || width > kPngMaxDim || height > kPngMaxDim || rgba.size() < count) {
        return false;
    }
    // Convert host uint32_t (R in low byte) to explicit byte order R, G, B, A for portability
    std::vector<uint8_t> bytes(count * 4);
    for (size_t i = 0; i < count; i++) {
        uint32_t p = rgba[i];
        bytes[i * 4 + 0] = uint8_t(p & 0xFFu);
        bytes[i * 4 + 1] = uint8_t((p >> 8) & 0xFFu);
        bytes[i * 4 + 2] = uint8_t((p >> 16) & 0xFFu);
        bytes[i * 4 + 3] = uint8_t((p >> 24) & 0xFFu);
    }
    size_t png_len = 0;
    void *png = tdefl_write_image_to_png_file_in_memory_ex(bytes.data(), int(width), int(height), 4, &png_len, 6, 0);
    if (!png || png_len == 0) {
        if (png) {
            mz_free(png);
        }
        return false;
    }
    FILE *f = fopen(path.string().c_str(), "wb");
    bool ok = f && fwrite(png, 1, png_len, f) == png_len;
    if (f) {
        fclose(f);
    }
    mz_free(png);
    return ok;
}

bool material_png_read_rgba(const std::filesystem::path &path, std::vector<uint32_t> &out_rgba, uint32_t &out_w,
                            uint32_t &out_h) {
    static constexpr uint8_t kMagic[8] = {0x89, 'P', 'N', 'G', 13, 10, 26, 10};
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        return false;
    }
    auto file_size = std::filesystem::file_size(path, ec);
    if (ec || file_size < 8 || file_size > kPngMaxBytes) {
        return false;
    }
    FILE *f = fopen(path.string().c_str(), "rb");
    if (!f) {
        return false;
    }
    std::vector<uint8_t> file(static_cast<size_t>(file_size));
    bool read_ok = fread(file.data(), 1, file.size(), f) == file.size();
    fclose(f);
    if (!read_ok || std::memcmp(file.data(), kMagic, 8) != 0) {
        return false;
    }

    uint32_t width = 0, height = 0, depth = 0, colour = 0, interlace = 0;
    uint8_t palette[256 * 4];
    for (int i = 0; i < 256; i++) {
        palette[i * 4 + 0] = 0;
        palette[i * 4 + 1] = 0;
        palette[i * 4 + 2] = 0;
        palette[i * 4 + 3] = 255;
    }
    std::vector<uint8_t> idat;
    idat.reserve(file.size());

    for (size_t at = 8; at + 12 <= file.size();) {
        uint32_t size = read_be32(file.data() + at);
        const uint8_t *type = file.data() + at + 4;
        const uint8_t *body = file.data() + at + 8;
        if (at + 12 + size_t(size) > file.size()) {
            return false;
        }
        if (std::memcmp(type, "IHDR", 4) == 0 && size >= 13) {
            width = read_be32(body);
            height = read_be32(body + 4);
            depth = body[8];
            colour = body[9];
            interlace = body[12];
        } else if (std::memcmp(type, "PLTE", 4) == 0) {
            for (uint32_t i = 0; i < 256 && i * 3 + 2 < size; i++) {
                std::memcpy(palette + i * 4, body + i * 3, 3);
            }
        } else if (std::memcmp(type, "tRNS", 4) == 0 && colour == 3) {
            for (uint32_t i = 0; i < 256 && i < size; i++) {
                palette[i * 4 + 3] = body[i];
            }
        } else if (std::memcmp(type, "IDAT", 4) == 0) {
            idat.insert(idat.end(), body, body + size);
        } else if (std::memcmp(type, "IEND", 4) == 0) {
            break;
        }
        at += 12 + size_t(size);
    }

    uint32_t channels = colour == 0 ? 1 : colour == 2 ? 3 : colour == 3 ? 1 : colour == 4 ? 2 : colour == 6 ? 4 : 0;
    if ((depth != 8 && depth != 16) || (colour == 3 && depth != 8) || channels == 0 || interlace != 0 || width == 0 ||
        height == 0 || width > kPngMaxDim || height > kPngMaxDim) {
        fprintf(stderr, "[scn materials] %s: unsupported PNG format (w=%u h=%u depth=%u colour=%u interlace=%u)\n",
                path.string().c_str(), width, height, depth, colour, interlace);
        return false;
    }

    const uint32_t sample_bytes = depth / 8;
    const uint32_t bpp = channels * sample_bytes;
    const size_t stride = size_t(width) * bpp;
    const size_t raw_length = (stride + 1) * height;
    std::vector<uint8_t> raw(raw_length);
    if (tinfl_decompress_mem_to_mem(raw.data(), raw.size(), idat.data(), idat.size(), kTinflParseZlibHeader) !=
        raw_length) {
        fprintf(stderr, "[scn materials] %s: failed to decompress PNG image data\n", path.string().c_str());
        return false;
    }

    for (uint32_t y = 0; y < height; y++) {
        uint8_t *row = raw.data() + size_t(y) * (stride + 1);
        const uint8_t filter = row[0];
        uint8_t *p = row + 1;
        const uint8_t *up = y > 0 ? raw.data() + size_t(y - 1) * (stride + 1) + 1 : nullptr;
        for (size_t x = 0; x < stride; x++) {
            int a = x >= bpp ? p[x - bpp] : 0;
            int b = up ? up[x] : 0;
            int c = (up && x >= bpp) ? up[x - bpp] : 0;
            switch (filter) {
            case 1: p[x] = uint8_t(p[x] + a); break;
            case 2: p[x] = uint8_t(p[x] + b); break;
            case 3: p[x] = uint8_t(p[x] + (a + b) / 2); break;
            case 4: p[x] = uint8_t(p[x] + paeth_predictor(a, b, c)); break;
            default: break;
            }
        }
    }

    out_rgba.resize(size_t(width) * height);
    for (uint32_t y = 0; y < height; y++) {
        const uint8_t *p = raw.data() + size_t(y) * (stride + 1) + 1;
        for (uint32_t x = 0; x < width; x++) {
            const uint8_t *px = p + size_t(x) * bpp;
            uint32_t r = 0, g = 0, b = 0, a = 255;
            switch (colour) {
            case 0: // grey
                r = g = b = px[0];
                break;
            case 2: // RGB
                r = px[0];
                g = px[sample_bytes];
                b = px[2 * sample_bytes];
                break;
            case 3: // indexed palette
                r = palette[px[0] * 4 + 0];
                g = palette[px[0] * 4 + 1];
                b = palette[px[0] * 4 + 2];
                a = palette[px[0] * 4 + 3];
                break;
            case 4: // grey + alpha
                r = g = b = px[0];
                a = px[sample_bytes];
                break;
            case 6: // RGBA
                r = px[0];
                g = px[sample_bytes];
                b = px[2 * sample_bytes];
                a = px[3 * sample_bytes];
                break;
            default: break;
            }
            out_rgba[size_t(y) * width + x] = r | (g << 8) | (b << 16) | (a << 24);
        }
    }
    out_w = width;
    out_h = height;
    return true;
}

void MaterialOverrideStore::configure(std::string_view materials_dir, std::string_view dump_dir) {
    entries_.clear();
    dumped_.clear();
    dump_dir_ready_ = false;
    dump_dir_ = dump_dir.empty() ? std::filesystem::path() : std::filesystem::path(dump_dir);

    if (!materials_dir.empty()) {
        std::filesystem::path dir(materials_dir);
        std::error_code ec;
        if (std::filesystem::is_directory(dir, ec)) {
            scan_directory(dir);
            std::filesystem::path manifest = dir / "materials.json";
            if (std::filesystem::is_regular_file(manifest, ec)) {
                load_manifest(manifest);
            }
            if (!entries_.empty()) {
                fprintf(stderr, "[scn materials] loaded %zu texture override(s) from %s\n", entries_.size(),
                        dir.string().c_str());
            }
        }
    }
    if (!dump_dir_.empty()) {
        fprintf(stderr, "[scn materials] dumping encountered textures and material maps to %s\n",
                dump_dir_.string().c_str());
    }
}

void MaterialOverrideStore::scan_directory(const std::filesystem::path &dir) {
    std::error_code ec;
    for (const auto &it : std::filesystem::directory_iterator(dir, ec)) {
        if (ec || !it.is_regular_file(ec)) {
            continue;
        }
        std::string name = it.path().filename().string();
        if (name.size() < 20) { // minimum: 16 hex + ".png"
            continue;
        }
        std::string_view sv(name);
        if (!sv.ends_with(".png") && !sv.ends_with(".PNG")) {
            continue;
        }
        sv.remove_suffix(4);
        if (sv.size() < 16) {
            continue;
        }
        uint64_t hash = 0;
        if (!material_fingerprint_parse(sv.substr(0, 16), hash)) {
            continue;
        }
        std::string_view suffix = sv.substr(16);
        if (suffix.empty()) {
            Entry &e = entries_[hash];
            if (!e.packed_is_explicit_mat) {
                e.packed_mat_path = it.path();
            }
        } else if (suffix == "_mat") {
            Entry &e = entries_[hash];
            e.packed_mat_path = it.path();
            e.packed_is_explicit_mat = true;
        } else if (suffix == "_normal") {
            entries_[hash].normal_path = it.path();
        } else if (suffix == "_roughness") {
            entries_[hash].roughness_path = it.path();
        } else if (suffix == "_specular") {
            entries_[hash].specular_path = it.path();
        } else if (suffix == "_metallic") {
            entries_[hash].metallic_path = it.path();
        }
    }
}

void MaterialOverrideStore::load_manifest(const std::filesystem::path &manifest_path) {
    FILE *f = fopen(manifest_path.string().c_str(), "rb");
    if (!f) {
        return;
    }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (len <= 0 || len > (16L << 20)) {
        fclose(f);
        return;
    }
    std::string text(size_t(len), '\0');
    bool ok = fread(text.data(), 1, text.size(), f) == text.size();
    fclose(f);
    if (!ok) {
        return;
    }

    cJSON *root = cJSON_ParseWithLength(text.data(), text.size());
    if (!root || !cJSON_IsObject(root)) {
        fprintf(stderr, "[scn materials] %s: invalid JSON\n", manifest_path.string().c_str());
        if (root) {
            cJSON_Delete(root);
        }
        return;
    }

    // Accept either { "<hash>": { ... } } or { "textures": { "<hash>": { ... } } }
    const cJSON *table = cJSON_GetObjectItemCaseSensitive(root, "textures");
    if (!cJSON_IsObject(table)) {
        table = root;
    }
    for (const cJSON *item = table->child; item != nullptr; item = item->next) {
        if (!item->string || !cJSON_IsObject(item)) {
            continue;
        }
        uint64_t hash = 0;
        if (!material_fingerprint_parse(item->string, hash)) {
            continue;
        }
        Entry &e = entries_[hash];
        e.has_rule = true;
        parse_rule_object(item, e.rule, item->string);
    }
    cJSON_Delete(root);
}

void MaterialOverrideStore::dump_texture(uint64_t hash, std::span<const uint32_t> albedo_texels, uint32_t albedo_w,
                                         uint32_t albedo_h, const ResolvedMaterial &mat) {
    if (dump_dir_.empty() || !dumped_.insert(hash).second) {
        return;
    }
    if (!dump_dir_ready_) {
        std::error_code ec;
        std::filesystem::create_directories(dump_dir_, ec);
        dump_dir_ready_ = !ec;
        if (!dump_dir_ready_) {
            fprintf(stderr, "[scn materials] failed to create dump directory %s\n", dump_dir_.string().c_str());
            return;
        }
    }
    const std::string hex = material_fingerprint_hex(hash);
    // Expand PS2 GS alpha (0x80 = opaque) to standard 0..255 so dumped albedos preview cleanly in image editors
    const size_t count = size_t(albedo_w) * albedo_h;
    std::vector<uint32_t> preview(count);
    for (size_t i = 0; i < count; i++) {
        uint32_t p = albedo_texels[i];
        uint32_t a = (p >> 24) & 0xFFu;
        uint32_t a_out = a >= 0x80u ? 255u : (a << 1);
        preview[i] = (p & 0x00FFFFFFu) | (a_out << 24);
    }
    material_png_write_rgba(dump_dir_ / (hex + ".png"), preview, albedo_w, albedo_h);
    if (!mat.skipped && !mat.texels.empty()) {
        material_png_write_rgba(dump_dir_ / (hex + "_mat.png"), mat.texels, mat.width, mat.height);
    }
}

ResolvedMaterial MaterialOverrideStore::resolve(std::span<const uint32_t> albedo_texels, const HeightMap &map,
                                                float base_strength, bool skip_unoverridden_cutout) {
    ResolvedMaterial out;
    const size_t base_count = size_t(map.width) * map.height;
    if (base_count == 0 || albedo_texels.size() < base_count) {
        return out;
    }

    if (!needs_fingerprint()) {
        if (skip_unoverridden_cutout && has_alpha_cutout(albedo_texels, map.width, map.height)) {
            out.skipped = true;
            return out;
        }
        out.texels = normal_map_from(albedo_texels, map, base_strength);
        out.width = map.width;
        out.height = map.height;
        return out;
    }

    const uint64_t hash = material_fingerprint(albedo_texels, map.width, map.height);
    auto found = entries_.find(hash);
    if (found == entries_.end()) {
        if (skip_unoverridden_cutout && has_alpha_cutout(albedo_texels, map.width, map.height)) {
            out.skipped = true;
            dump_texture(hash, albedo_texels, map.width, map.height, out);
            return out;
        }
        out.texels = normal_map_from(albedo_texels, map, base_strength);
        out.width = map.width;
        out.height = map.height;
        dump_texture(hash, albedo_texels, map.width, map.height, out);
        return out;
    }

    const Entry &entry = found->second;
    const MaterialRule &rule = entry.rule;
    out.overridden = true;

    if (entry.has_rule && rule.skip) {
        out.skipped = true;
        dump_texture(hash, albedo_texels, map.width, map.height, out);
        return out;
    }

    out.params.strength_scale_256 =
        uint16_t(std::clamp(std::lround(rule.normal_strength * 256.0f), 0L, 4095L));
    out.params.profile = uint8_t(rule.profile) & 0xFu;
    out.params.metallic = uint8_t(std::clamp(std::lround(rule.metallic * 255.0f), 0L, 255L));
    out.params.alpha_is_metallic = rule.alpha_is_metallic ? 1 : 0;

    if (entry.has_any_png()) {
        LoadedImage packed, normal_img, rough_img, spec_img, metal_img;
        const bool has_packed = packed.load_scaled(entry.packed_mat_path, map.width, map.height);
        const bool has_normal = normal_img.load_scaled(entry.normal_path, map.width, map.height);
        const bool has_rough = rough_img.load_scaled(entry.roughness_path, map.width, map.height);
        const bool has_spec = spec_img.load_scaled(entry.specular_path, map.width, map.height);
        const bool has_metal = metal_img.load_scaled(entry.metallic_path, map.width, map.height);

        const uint32_t max_scale = std::max({packed.scale, normal_img.scale, rough_img.scale, spec_img.scale,
                                             metal_img.scale});
        if (max_scale > 0) {
            if (has_metal) {
                out.params.alpha_is_metallic = 1;
            }
            const bool alpha_is_metallic = out.params.alpha_is_metallic != 0;
            const uint32_t out_w = map.width * max_scale;
            const uint32_t out_h = map.height * max_scale;

            // Fast path: single packed PNG at target resolution with no separate component overrides
            if (has_packed && !has_normal && !has_rough && !has_spec && !has_metal) {
                out.texels = std::move(packed.rgba);
                out.width = packed.w;
                out.height = packed.h;
            } else {
                // Only derive procedural channels when at least one channel is not supplied by sidecar PNGs
                const bool need_proc =
                    !has_packed && (!has_normal || !has_rough || (!has_spec && !has_metal));
                std::vector<uint32_t> proc;
                if (need_proc) {
                    if (has_metal && !has_normal) {
                        // Mask-guided region-isolated derivation: extract rough metal detail (rivets, dents, worn
                        // edges) and dielectric detail independently from the original texture without brightness
                        // inversion across the metal boundary.
                        std::vector<uint8_t> base_mask(size_t(map.width) * map.height);
                        for (uint32_t y = 0; y < map.height; y++) {
                            const float v = (float(y) + 0.5f) / float(map.height);
                            for (uint32_t x = 0; x < map.width; x++) {
                                const float u = (float(x) + 0.5f) / float(map.width);
                                base_mask[size_t(y) * map.width + x] =
                                    (metal_img.w == map.width && metal_img.h == map.height)
                                        ? uint8_t(metal_img.rgba[size_t(y) * map.width + x] & 0xFFu)
                                        : sample_channel_bilinear(metal_img.rgba, metal_img.w, metal_img.h, u, v, 0,
                                                                  map.across, map.down);
                            }
                        }
                        // Pass seam_carve into masked dielectric derivation (roughness_bias is applied once below)
                        const MaterialAdjust masked_adjust = {0.0f, 1.0f, entry.has_rule ? rule.adjust.seam_carve : 0.0f};
                        proc = normal_map_from_masked(albedo_texels, base_mask, map, base_strength, masked_adjust);
                    } else {
                        proc = normal_map_from(albedo_texels, map, base_strength);
                    }
                }

                // Fast path: 1x mask-guided derivation with no higher-res or separate overrides
                if (!has_packed && !has_normal && !has_rough && !has_spec && has_metal && max_scale == 1 &&
                    !proc.empty()) {
                    out.texels = std::move(proc);
                    out.width = map.width;
                    out.height = map.height;
                } else {
                    out.texels.resize(size_t(out_w) * out_h);
                    for (uint32_t y = 0; y < out_h; y++) {
                        const float v = (float(y) + 0.5f) / float(out_h);
                        for (uint32_t x = 0; x < out_w; x++) {
                            const float u = (float(x) + 0.5f) / float(out_w);
                            uint32_t base_px = 0x80808080u;
                            if (has_packed) {
                                base_px = (packed.w == out_w && packed.h == out_h)
                                              ? packed.rgba[size_t(y) * out_w + x]
                                              : sample_packed_bilinear(packed.rgba, packed.w, packed.h, u, v,
                                                                       map.across, map.down);
                            } else if (!proc.empty()) {
                                base_px = (map.width == out_w && map.height == out_h)
                                              ? proc[size_t(y) * out_w + x]
                                              : sample_packed_bilinear(proc, map.width, map.height, u, v, map.across,
                                                                       map.down);
                            }

                            uint32_t r = base_px & 0xFFu;
                            uint32_t g = (base_px >> 8) & 0xFFu;
                            uint32_t b = (base_px >> 16) & 0xFFu;
                            uint32_t a = (base_px >> 24) & 0xFFu;

                            if (has_normal) {
                                uint32_t npx =
                                    (normal_img.w == out_w && normal_img.h == out_h)
                                        ? normal_img.rgba[size_t(y) * out_w + x]
                                        : sample_packed_bilinear(normal_img.rgba, normal_img.w, normal_img.h, u, v,
                                                                 map.across, map.down);
                                r = npx & 0xFFu;
                                g = (npx >> 8) & 0xFFu;
                            }
                            if (has_rough) {
                                b = (rough_img.w == out_w && rough_img.h == out_h)
                                        ? (rough_img.rgba[size_t(y) * out_w + x] & 0xFFu)
                                        : sample_channel_bilinear(rough_img.rgba, rough_img.w, rough_img.h, u, v, 0,
                                                                  map.across, map.down);
                            }
                            if (has_metal) {
                                a = (metal_img.w == out_w && metal_img.h == out_h)
                                        ? (metal_img.rgba[size_t(y) * out_w + x] & 0xFFu)
                                        : sample_channel_bilinear(metal_img.rgba, metal_img.w, metal_img.h, u, v, 0,
                                                                  map.across, map.down);
                            } else if (has_spec) {
                                a = (spec_img.w == out_w && spec_img.h == out_h)
                                        ? (spec_img.rgba[size_t(y) * out_w + x] & 0xFFu)
                                        : sample_channel_bilinear(spec_img.rgba, spec_img.w, spec_img.h, u, v, 0,
                                                                  map.across, map.down);
                            }

                            out.texels[size_t(y) * out_w + x] = r | (g << 8) | (b << 16) | (a << 24);
                        }
                    }
                    out.width = out_w;
                    out.height = out_h;
                }
            }

            if (entry.has_rule) {
                normal_map_apply_adjust(out.texels, rule.adjust, alpha_is_metallic);
            }
            dump_texture(hash, albedo_texels, map.width, map.height, out);
            return out;
        }
    }

    // Rule-only override (or fallback when sidecar PNG failed validation)
    out.texels = normal_map_from(albedo_texels, map, base_strength, rule.adjust);
    out.width = map.width;
    out.height = map.height;
    dump_texture(hash, albedo_texels, map.width, map.height, out);
    return out;
}

void set_default_materials_dir(std::string_view path) {
    materials_dir_storage().assign(path);
}

const std::string &default_materials_dir() {
    return materials_dir_storage();
}

} // namespace scn
