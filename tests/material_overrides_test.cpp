// Texture-fingerprint material overrides, presets, sidecar PNGs, and dumper (port/gs/scene/material_overrides.h)
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "material_overrides.h"

namespace {

int failures = 0;

#define CHECK(x)                                                          \
    do {                                                                  \
        if (!(x)) {                                                       \
            fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #x); \
            failures++;                                                   \
        }                                                                 \
    } while (0)

uint32_t rgba(uint32_t r, uint32_t g, uint32_t b, uint32_t a = 0x80) {
    return (r & 0xFFu) | ((g & 0xFFu) << 8) | ((b & 0xFFu) << 16) | ((a & 0xFFu) << 24);
}

std::vector<uint32_t> make_pattern(uint32_t w, uint32_t h, uint32_t seed) {
    std::vector<uint32_t> out(size_t(w) * h);
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            uint32_t v = (x * 17u + y * 31u + seed * 53u) & 0xFFu;
            uint32_t a = (x == 0 && y == 0) ? 0x40u : 0x80u;
            out[size_t(y) * w + x] = rgba(v, (v + 40u) & 0xFFu, (v + 80u) & 0xFFu, a);
        }
    }
    return out;
}

void write_text(const std::filesystem::path &path, const std::string &text) {
    std::ofstream out(path, std::ios::binary);
    out.write(text.data(), std::streamsize(text.size()));
}

} // namespace

int main() {
    namespace fs = std::filesystem;
    using scn::Edge;

    // 1. Fingerprint determinism, dimension sensitivity, and hex round-trip
    auto flat8 = std::vector<uint32_t>(8, rgba(100, 100, 100));
    uint64_t h4x2 = scn::material_fingerprint(flat8, 4, 2);
    uint64_t h2x4 = scn::material_fingerprint(flat8, 2, 4);
    CHECK(h4x2 != 0 && h2x4 != 0 && h4x2 != h2x4);
    CHECK(h4x2 == scn::material_fingerprint(flat8, 4, 2));
    std::string hex = scn::material_fingerprint_hex(h4x2);
    CHECK(hex.size() == 16);
    uint64_t parsed = 0;
    CHECK(scn::material_fingerprint_parse(hex, parsed) && parsed == h4x2);
    CHECK(!scn::material_fingerprint_parse("short", parsed));
    CHECK(!scn::material_fingerprint_parse("zzzzzzzzzzzzzzzz", parsed));

    // 2. Named presets and shading profiles
    scn::MaterialRule r;
    CHECK(scn::material_preset_apply("metal", r) && r.metallic > 0.7f && r.profile == scn::MaterialProfile::metal && !r.skip);
    CHECK(scn::material_preset_apply("rusted_iron", r) && r.profile == scn::MaterialProfile::metal && !r.skip);
    CHECK(scn::material_preset_apply("emissive", r) && r.skip);
    CHECK(scn::material_preset_apply("wet_stone", r) && r.adjust.roughness_bias < -0.2f &&
          r.profile == scn::MaterialProfile::wet_stone && !r.skip);
    CHECK(scn::material_preset_apply("wood", r) && r.profile == scn::MaterialProfile::wood);
    CHECK(scn::material_preset_apply("dirt", r) && r.profile == scn::MaterialProfile::dirt && r.adjust.specular_scale == 0.0f);
    CHECK(scn::material_preset_apply("scales", r) && r.profile == scn::MaterialProfile::scales);
    CHECK(!scn::material_preset_apply("nonexistent_preset", r));
    scn::MaterialProfile prof = scn::MaterialProfile::dry_stone;
    CHECK(scn::material_profile_parse("wet_stone", prof) && prof == scn::MaterialProfile::wet_stone);
    CHECK(scn::material_profile_parse("leather", prof) && prof == scn::MaterialProfile::scales);
    CHECK(!scn::material_profile_parse("invalid_profile", prof));

    // Temp workspace
    fs::path tmp = fs::temp_directory_path() / "kf4_material_overrides_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::path mat_dir = tmp / "materials";
    fs::path dump_dir = tmp / "dump";
    fs::create_directories(mat_dir, ec);

    // 3. Lossless RGBA8 PNG round-trip
    auto png_in = make_pattern(8, 8, 1);
    fs::path png_path = tmp / "roundtrip.png";
    CHECK(scn::material_png_write_rgba(png_path, png_in, 8, 8));
    std::vector<uint32_t> png_out;
    uint32_t pw = 0, ph = 0;
    CHECK(scn::material_png_read_rgba(png_path, png_out, pw, ph));
    CHECK(pw == 8 && ph == 8 && png_out == png_in);

    // 4. Disabled store has zero fingerprint overhead and returns procedural output
    const scn::HeightMap map8 = {8, 8, Edge::wrap, Edge::wrap};
    scn::MaterialOverrideStore empty_store;
    empty_store.configure("", "");
    CHECK(!empty_store.needs_fingerprint());
    auto plain_tex = make_pattern(8, 8, 2);
    auto base_mat = empty_store.resolve(plain_tex, map8, 4.0f);
    CHECK(!base_mat.overridden && !base_mat.skipped && base_mat.width == 8 && base_mat.height == 8);
    CHECK(base_mat.params.strength_scale_256 == 256 && base_mat.params.metallic == 0 &&
          base_mat.params.alpha_is_metallic == 0);

    // 5. Prepare fixtures for manifest rules + sidecars + dumper
    auto emissive_tex = make_pattern(8, 8, 10);
    auto metal_tex = make_pattern(8, 8, 11);
    auto packed2x_tex = make_pattern(8, 8, 12);
    auto barrel_tex = make_pattern(8, 8, 13);
    auto badscale_tex = make_pattern(8, 8, 14);

    std::string h_emissive = scn::material_fingerprint_hex(scn::material_fingerprint(emissive_tex, 8, 8));
    std::string h_metal = scn::material_fingerprint_hex(scn::material_fingerprint(metal_tex, 8, 8));
    std::string h_packed2x = scn::material_fingerprint_hex(scn::material_fingerprint(packed2x_tex, 8, 8));
    std::string h_barrel = scn::material_fingerprint_hex(scn::material_fingerprint(barrel_tex, 8, 8));
    std::string h_badscale = scn::material_fingerprint_hex(scn::material_fingerprint(badscale_tex, 8, 8));

    write_text(mat_dir / "materials.json",
               "{\n"
               "  \"textures\": {\n"
               "    \"" + h_emissive + "\": { \"preset\": \"emissive\", \"note\": \"lava\" },\n"
               "    \"" + h_metal + "\": { \"preset\": \"metal\", \"normal_strength\": 0.5, \"metallic\": 0.9 },\n"
               "    \"" + h_packed2x + "\": { \"roughness_bias\": -0.10, \"normal_strength\": 1.5 }\n"
               "  }\n"
               "}\n");

    // Both <hash>.png (decoy) and <hash>_mat.png (2x packed, preferred)
    std::vector<uint32_t> decoy(64, rgba(10, 10, 10, 10));
    std::vector<uint32_t> mat2x(16 * 16, rgba(140, 120, 180, 200));
    CHECK(scn::material_png_write_rgba(mat_dir / (h_packed2x + ".png"), decoy, 8, 8));
    CHECK(scn::material_png_write_rgba(mat_dir / (h_packed2x + "_mat.png"), mat2x, 16, 16));

    // Mixed-material prop (barrel): 2x _normal.png + 2x _metallic.png, procedural roughness upsampled
    std::vector<uint32_t> barrel_nrm(16 * 16, rgba(160, 110, 255, 255));
    std::vector<uint32_t> barrel_met(16 * 16, rgba(0, 0, 0, 255));
    for (uint32_t y = 4; y < 8; y++) {
        for (uint32_t x = 0; x < 16; x++) {
            barrel_met[y * 16 + x] = rgba(255, 255, 255, 255); // iron hoop band
        }
    }
    CHECK(scn::material_png_write_rgba(mat_dir / (h_barrel + "_normal.png"), barrel_nrm, 16, 16));
    CHECK(scn::material_png_write_rgba(mat_dir / (h_barrel + "_metallic.png"), barrel_met, 16, 16));

    // Invalid scale sidecar (10x10 for 8x8 base) -> should fall back cleanly
    std::vector<uint32_t> bad10(10 * 10, rgba(128, 128, 128, 128));
    CHECK(scn::material_png_write_rgba(mat_dir / (h_badscale + "_mat.png"), bad10, 10, 10));

    scn::MaterialOverrideStore store;
    store.configure(mat_dir.string(), dump_dir.string());
    CHECK(store.needs_fingerprint());
    CHECK(store.override_count() == 5);

    // Emissive skipped, albedo still dumped (with GS alpha expanded), no _mat.png dumped
    auto res_emissive = store.resolve(emissive_tex, map8, 4.0f);
    CHECK(res_emissive.overridden && res_emissive.skipped && res_emissive.texels.empty());
    CHECK(fs::exists(dump_dir / (h_emissive + ".png")));
    CHECK(!fs::exists(dump_dir / (h_emissive + "_mat.png")));
    std::vector<uint32_t> dumped_albedo;
    CHECK(scn::material_png_read_rgba(dump_dir / (h_emissive + ".png"), dumped_albedo, pw, ph));
    CHECK(((dumped_albedo[0] >> 24) & 0xFFu) == 128); // 0x40 * 2
    CHECK(((dumped_albedo[1] >> 24) & 0xFFu) == 255); // 0x80 -> 255

    // Metal preset + parameter overrides
    auto res_metal = store.resolve(metal_tex, map8, 4.0f);
    CHECK(res_metal.overridden && !res_metal.skipped && res_metal.width == 8 && res_metal.height == 8);
    CHECK(res_metal.params.strength_scale_256 == 128);
    CHECK(res_metal.params.metallic >= 229 && res_metal.params.metallic <= 230);
    CHECK(res_metal.params.alpha_is_metallic == 0);
    CHECK(fs::exists(dump_dir / (h_metal + "_mat.png")));

    // 2x packed sidecar preferred over decoy, with JSON roughness_bias and normal_strength applied
    auto res_packed2x = store.resolve(packed2x_tex, map8, 4.0f);
    CHECK(res_packed2x.overridden && res_packed2x.width == 16 && res_packed2x.height == 16);
    CHECK(res_packed2x.params.strength_scale_256 == 384);
    CHECK((res_packed2x.texels[0] & 0xFFu) == 140);
    CHECK(((res_packed2x.texels[0] >> 8) & 0xFFu) == 120);
    CHECK(((res_packed2x.texels[0] >> 16) & 0xFFu) < 160); // 180 - 0.10*255 ~= 155
    CHECK(((res_packed2x.texels[0] >> 24) & 0xFFu) == 200);

    // Mixed-material barrel: 2x normal + 2x metallic + upsampled procedural roughness
    auto res_barrel = store.resolve(barrel_tex, map8, 4.0f);
    CHECK(res_barrel.overridden && res_barrel.width == 16 && res_barrel.height == 16);
    CHECK(res_barrel.params.alpha_is_metallic == 1);
    CHECK((res_barrel.texels[0] & 0xFFu) == 160);
    CHECK(((res_barrel.texels[0] >> 8) & 0xFFu) == 110);
    CHECK(((res_barrel.texels[0] >> 24) & 0xFFu) == 0);          // wood stave
    CHECK(((res_barrel.texels[5 * 16] >> 24) & 0xFFu) == 255);   // iron hoop

    // Invalid sidecar scale gracefully falls back to 1x procedural
    auto res_bad = store.resolve(badscale_tex, map8, 4.0f);
    CHECK(!res_bad.skipped && res_bad.width == 8 && res_bad.height == 8);

    // Alpha-cutout foliage card (un-overridden) is skipped when skip_unoverridden_cutout is set, while an explicit
    // override on a cutout texture (e.g. iron grate) is preserved
    std::vector<uint32_t> foliage_tex(64, rgba(40, 120, 45, 0x80));
    std::vector<uint32_t> grate_tex(64, rgba(70, 72, 75, 0x80));
    for (size_t i = 0; i < 32; i++) {
        foliage_tex[i] = rgba(0, 0, 0, 0x00);
        grate_tex[i] = rgba(0, 0, 0, 0x00);
    }
    auto res_foliage_skip = empty_store.resolve(foliage_tex, map8, 4.0f, true);
    CHECK(res_foliage_skip.skipped && res_foliage_skip.texels.empty());
    auto res_foliage_dump = store.resolve(foliage_tex, map8, 4.0f, true);
    std::string h_foliage = scn::material_fingerprint_hex(scn::material_fingerprint(foliage_tex, 8, 8));
    CHECK(res_foliage_dump.skipped && fs::exists(dump_dir / (h_foliage + ".png")) &&
          !fs::exists(dump_dir / (h_foliage + "_mat.png")));

    std::string h_grate = scn::material_fingerprint_hex(scn::material_fingerprint(grate_tex, 8, 8));
    write_text(mat_dir / "materials.json", "{\"" + h_grate + "\": {\"preset\": \"metal\"}}");
    scn::MaterialOverrideStore grate_store;
    grate_store.configure(mat_dir.string(), "");
    auto res_grate = grate_store.resolve(grate_tex, map8, 4.0f, true);
    CHECK(res_grate.overridden && !res_grate.skipped && res_grate.params.metallic > 200);

    fs::remove_all(tmp, ec);
    return failures ? 1 : 0;
}
