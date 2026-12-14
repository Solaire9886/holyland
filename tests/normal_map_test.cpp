// Packed material maps (Nx, Ny, roughness, specular) derived from texture colour/brightness (port/gs/scene/normal_map.h)
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "normal_map.h"

namespace {

int failures = 0;

#define CHECK(x)                                                          \
    do {                                                                  \
        if (!(x)) {                                                       \
            fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #x); \
            failures++;                                                   \
        }                                                                 \
    } while (0)

uint32_t rgba(uint32_t r, uint32_t g, uint32_t b) {
    return (r & 0xFF) | ((g & 0xFF) << 8) | ((b & 0xFF) << 16) | 0xFF000000u;
}
uint32_t grey(uint32_t v) {
    return rgba(v, v, v);
}
uint32_t packed_mat(uint32_t x, uint32_t y, uint32_t r, uint32_t s) {
    return (x & 0xFF) | ((y & 0xFF) << 8) | ((r & 0xFF) << 16) | ((s & 0xFF) << 24);
}
int nx(uint32_t c) {
    return int(c & 0xFF) - 128;
}
int ny(uint32_t c) {
    return int((c >> 8) & 0xFF) - 128;
}
uint32_t rough(uint32_t c) {
    return (c >> 16) & 0xFF;
}
uint32_t spec(uint32_t c) {
    return (c >> 24) & 0xFF;
}

// 8 x 8, brighter along U (or along V)
std::vector<uint32_t> ramp(bool along_u) {
    std::vector<uint32_t> t(64);
    for (uint32_t y = 0; y < 8; y++) {
        for (uint32_t x = 0; x < 8; x++) {
            t[y * 8 + x] = grey((along_u ? x : y) * 32);
        }
    }
    return t;
}

// 16 x 16: bright stone face with a dark vertical mortar seam down the centre
std::vector<uint32_t> stone_with_seam() {
    std::vector<uint32_t> t(16 * 16, grey(180));
    for (uint32_t y = 0; y < 16; y++) {
        t[y * 16 + 7] = grey(24);
        t[y * 16 + 8] = grey(24);
    }
    return t;
}

// 16 x 16: alternating 1-pixel checker grain around mid-grey
std::vector<uint32_t> grainy() {
    std::vector<uint32_t> t(16 * 16);
    for (uint32_t y = 0; y < 16; y++) {
        for (uint32_t x = 0; x < 16; x++) {
            t[y * 16 + x] = grey(((x + y) & 1) ? 160 : 80);
        }
    }
    return t;
}

} // namespace

int main() {
    using scn::Edge;
    const scn::HeightMap wrapped = {8, 8, Edge::wrap, Edge::wrap}, clamped = {8, 8, Edge::clamp, Edge::clamp};
    const scn::HeightMap wrapped16 = {16, 16, Edge::wrap, Edge::wrap};

    // Flat uniform grey: zero normal slope, consistent baseline roughness and dielectric specular
    auto flat_grey = scn::normal_map_from(std::vector<uint32_t>(64, grey(90)), wrapped, 4.0f);
    CHECK(flat_grey.size() == 64);
    for (uint32_t c : flat_grey) {
        CHECK(nx(c) == 0 && ny(c) == 0);
        CHECK(rough(c) >= 170 && rough(c) <= 200);
        CHECK(spec(c) >= 100 && spec(c) <= 145);
    }

    // Rising along U: the normal leans back along U alone
    auto u = scn::normal_map_from(ramp(true), clamped, 4.0f);
    CHECK(u.size() == 64);
    CHECK(nx(u[3 * 8 + 3]) < -10 && ny(u[3 * 8 + 3]) == 0);
    auto v = scn::normal_map_from(ramp(false), clamped, 4.0f);
    CHECK(ny(v[3 * 8 + 3]) < -10 && nx(v[3 * 8 + 3]) == 0);

    // Wrapped: the ramp's end meets its start, giving an opposite lean at the seam
    auto w = scn::normal_map_from(ramp(true), wrapped, 4.0f);
    CHECK(nx(w[size_t{24}]) > 0);
    CHECK(nx(u[size_t{24}]) < 0);

    // Recessed mortar seam is rougher and less specular than raised stone face
    auto seam = scn::normal_map_from(stone_with_seam(), wrapped16, 4.0f);
    CHECK(seam.size() == 256);
    uint32_t in_seam = seam[8 * 16 + 7];
    uint32_t on_face = seam[8 * 16 + 0];
    CHECK(rough(in_seam) > rough(on_face) + 15);
    CHECK(spec(in_seam) + 15 < spec(on_face));

    // High-frequency grain raises roughness compared with a smooth flat texture of the same mean brightness
    auto smooth_mid = scn::normal_map_from(std::vector<uint32_t>(256, grey(120)), wrapped16, 4.0f);
    auto rough_mid = scn::normal_map_from(grainy(), wrapped16, 4.0f);
    CHECK(rough(rough_mid[8 * 16 + 8]) > rough(smooth_mid[8 * 16 + 8]) + 15);

    // Saturated colour is rougher and less specular than neutral grey of comparable brightness
    auto sat = scn::normal_map_from(std::vector<uint32_t>(64, rgba(180, 30, 30)), wrapped, 4.0f);
    CHECK(rough(sat[0]) > rough(flat_grey[0]));
    CHECK(spec(sat[0]) < spec(flat_grey[0]));

    // Dark low-contrast seam (typical 4-bit PS2 range 25..95) still yields strong relief and roughness contrast
    std::vector<uint32_t> dark_stone(16 * 16, grey(95));
    for (uint32_t y = 0; y < 16; y++) {
        dark_stone[y * 16 + 7] = grey(25);
        dark_stone[y * 16 + 8] = grey(25);
    }
    auto dark_mat = scn::normal_map_from(dark_stone, wrapped16, 4.0f);
    CHECK(nx(dark_mat[8 * 16 + 6]) > 15);
    CHECK(nx(dark_mat[8 * 16 + 9]) < -15);
    CHECK(rough(dark_mat[8 * 16 + 7]) > rough(dark_mat[8 * 16 + 0]) + 15);

    // Halved: sizes preserved, flat stays identical, opposite slopes cancel AND widen roughness
    const uint32_t flat_sample = packed_mat(128, 128, 128, 140);
    auto half = scn::normal_map_halved(std::vector<uint32_t>(64, flat_sample), 8, 8);
    CHECK(half.size() == 16 && half[0] == flat_sample);
    auto narrow = scn::normal_map_halved(std::vector<uint32_t>(8, flat_sample), 1, 8);
    CHECK(narrow.size() == 4 && narrow[0] == flat_sample);

    // Opposing X normals (-0.5 and +0.5) cancel in slope and increase mip roughness via normal variance
    std::vector<uint32_t> ridge = {
        packed_mat(64, 128, 128, 140), packed_mat(192, 128, 128, 140),
        packed_mat(64, 128, 128, 140), packed_mat(192, 128, 128, 140),
    };
    auto down = scn::normal_map_halved(ridge, 2, 2);
    CHECK(down.size() == 1);
    CHECK(std::abs(nx(down[0])) <= 1 && std::abs(ny(down[0])) <= 1);
    CHECK(rough(down[0]) > 140);
    CHECK(spec(down[0]) == 140);

    // MaterialAdjust shifts roughness and scales specular (preserving alpha when alpha_is_metallic)
    const scn::MaterialAdjust wet = {-0.25f, 1.30f};
    auto wet_grey = scn::normal_map_from(std::vector<uint32_t>(64, grey(90)), wrapped, 4.0f, wet);
    CHECK(wet_grey.size() == 64);
    CHECK(rough(wet_grey[0]) + 40 < rough(flat_grey[0]));
    CHECK(spec(wet_grey[0]) > spec(flat_grey[0]) + 20);

    std::vector<uint32_t> sidecar = {packed_mat(128, 128, 150, 200)};
    scn::normal_map_apply_adjust(sidecar, {-0.20f, 0.50f}, true);
    CHECK(rough(sidecar[0]) < 110);
    CHECK(spec(sidecar[0]) == 200); // metallic alpha untouched when alpha_is_metallic == true
    scn::normal_map_apply_adjust(sidecar, {0.0f, 0.50f}, false);
    CHECK(spec(sidecar[0]) == 100);

    // Broad multi-scale mortar pillowing already bevels the shoulder 2 px from the seam, and explicit seam_carve
    // deepens both the edge and shoulder further without amplifying subtle 4-bit speckles
    CHECK(std::abs(nx(seam[8 * 16 + 5])) > 25);
    auto seam_carved = scn::normal_map_from(stone_with_seam(), wrapped16, 4.0f, {0.0f, 1.0f, 1.0f});
    CHECK(std::abs(nx(seam_carved[8 * 16 + 6])) > std::abs(nx(seam[8 * 16 + 6])));
    CHECK(std::abs(nx(seam_carved[8 * 16 + 5])) > std::abs(nx(seam[8 * 16 + 5])));

    std::vector<uint32_t> subtle_speckle(16 * 16, grey(140));
    subtle_speckle[8 * 16 + 8] = grey(126); // mild speckle below seam noise floor
    auto speck_plain = scn::normal_map_from(subtle_speckle, wrapped16, 4.0f, {0.0f, 1.0f, 0.0f});
    auto speck_carved = scn::normal_map_from(subtle_speckle, wrapped16, 4.0f, {0.0f, 1.0f, 1.0f});
    CHECK(speck_plain == speck_carved);

    // Directional line-valley detector: a continuous diagonal mortar channel produces stronger beveled relief than
    // an isolated 2x2 dark pit of identical contrast (prevents pumice/sponge artifacts on speckled stone/dirt)
    const scn::HeightMap wrapped32 = {32, 32, Edge::wrap, Edge::wrap};
    std::vector<uint32_t> diag_mortar(32 * 32, grey(160));
    std::vector<uint32_t> isolated_pit(32 * 32, grey(160));
    for (uint32_t i = 0; i < 32; i++) {
        diag_mortar[i * 32 + i] = grey(30);
        diag_mortar[i * 32 + ((i + 1) & 31)] = grey(30);
    }
    for (uint32_t y = 15; y <= 16; y++) {
        for (uint32_t x = 15; x <= 16; x++) {
            isolated_pit[y * 32 + x] = grey(30);
        }
    }
    auto diag_mat = scn::normal_map_from(diag_mortar, wrapped32, 4.0f);
    auto pit_mat = scn::normal_map_from(isolated_pit, wrapped32, 4.0f);
    int diag_slope = std::abs(nx(diag_mat[16 * 32 + 14])) + std::abs(ny(diag_mat[16 * 32 + 14]));
    int pit_slope = std::abs(nx(pit_mat[16 * 32 + 13])) + std::abs(ny(pit_mat[16 * 32 + 13]));
    CHECK(diag_slope > pit_slope + 20);
    CHECK(rough(diag_mat[16 * 32 + 16]) > rough(diag_mat[4 * 32 + 20]) + 20);

    // Directional ridge detector: a thin bright horizontal brick-edge highlight lip raises clean opposing Y normals
    std::vector<uint32_t> brick_lip(32 * 32, grey(90));
    for (uint32_t x = 0; x < 32; x++) {
        brick_lip[16 * 32 + x] = grey(150);
    }
    auto lip_mat = scn::normal_map_from(brick_lip, wrapped32, 4.0f);
    CHECK(ny(lip_mat[15 * 32 + 16]) < -25);
    CHECK(ny(lip_mat[17 * 32 + 16]) > 25);

    // Mask-guided region-isolated derivation: dark iron strap over lighter wood protrudes (no brightness inversion)
    // and extracts internal rivet relief + aged forged-iron roughness inside the metal region
    std::vector<uint32_t> wood_iron(16 * 16, rgba(130, 95, 65));
    std::vector<uint8_t> iron_mask(16 * 16, 0);
    for (uint32_t y = 5; y <= 10; y++) {
        for (uint32_t x = 0; x < 16; x++) {
            wood_iron[y * 16 + x] = rgba(30, 30, 32); // dark iron strap (darker than wood)
            iron_mask[y * 16 + x] = 255;
        }
    }
    // Bright painted rivet dot centered at (8, 7..8) inside the dark iron strap
    wood_iron[7 * 16 + 8] = rgba(58, 58, 60);
    wood_iron[8 * 16 + 8] = rgba(58, 58, 60);
    // Vertical wood stave seam in the dielectric region (y=0..4, 11..15)
    for (uint32_t y = 0; y < 16; y++) {
        if (iron_mask[y * 16 + 3] == 0) {
            wood_iron[y * 16 + 3] = rgba(28, 20, 14);
        }
    }
    auto masked = scn::normal_map_from_masked(wood_iron, iron_mask, wrapped16, 4.0f);
    CHECK(masked.size() == 256);
    // Top edge of protruding strap (y=5) leans upward (ny < 0); bottom edge (y=10) leans downward (ny > 0)
    CHECK(ny(masked[5 * 16 + 2]) < -15);
    CHECK(ny(masked[10 * 16 + 2]) > 15);
    // Rivet at x=8 raises left slope (x=7: nx < 0) and right slope (x=9: nx > 0)
    CHECK(nx(masked[7 * 16 + 7]) < -5);
    CHECK(nx(masked[7 * 16 + 9]) > 5);
    // Metallic alpha preserved, and iron roughness is smoother than wood while staying rough/aged (not chrome)
    CHECK(spec(masked[7 * 16 + 2]) == 255);
    CHECK(spec(masked[1 * 16 + 2]) == 0);
    CHECK(rough(masked[7 * 16 + 2]) >= 80 && rough(masked[7 * 16 + 2]) <= 185);
    CHECK(rough(masked[7 * 16 + 8]) < rough(masked[7 * 16 + 2])); // rivet top worn slightly smoother than flat iron
    // Masked derivation honors seam_carve on dielectric wood stave joints
    auto masked_carved = scn::normal_map_from_masked(wood_iron, iron_mask, wrapped16, 4.0f, {0.0f, 1.0f, 1.0f});
    CHECK(std::abs(nx(masked_carved[2 * 16 + 2])) > std::abs(nx(masked[2 * 16 + 2])) + 5);

    CHECK(scn::normal_map_from(std::vector<uint32_t>(10), wrapped, 4.0f).empty());
    CHECK(scn::normal_map_from_masked(std::vector<uint32_t>(10), iron_mask, wrapped16, 4.0f).empty());
    CHECK(scn::normal_map_halved({}, 0, 0).empty());
    return failures ? 1 : 0;
}
