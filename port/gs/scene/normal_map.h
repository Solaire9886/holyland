// Packed surface material maps derived from a texture's colour and brightness (the scene renderer's KF4_SCN_NORMALS):
// dark taken as recessed, light as raised. Input texels are RGBA8, red in the low byte. Output texels are RGBA8:
//   R, G: tangent-space normal X (along U) and Y (along V), 128 is 0 and 127 steps are 1 (Z is reconstructed in the
//         shader as sqrt(max(1 - x^2 - y^2, 0)))
//   B:    perceptual roughness, 0..255 mapped to [0, 1]
//   A:    specular reflectance (F0 weight; 128 is standard dielectric ~0.04, lower in recessed cavities)
// A flat uniform texture gives R = 128, G = 128 everywhere.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace scn {

// What lies past a texture's edge: its other side, or the edge's texel again
enum class Edge : uint8_t { wrap, clamp };

struct HeightMap {
    uint32_t width = 0, height = 0;
    Edge across = Edge::wrap, down = Edge::wrap;
};

// The packed material map (Nx, Ny, roughness, specular) of width * height texels. strength: the height of white over
// black, in texels. Empty if texels is smaller than the map or the map is empty.
std::vector<uint32_t> normal_map_from(std::span<const uint32_t> texels, const HeightMap &map, float strength);

// The next mip level down (each side halved, 1 at least): averages normal slopes, folds sub-texel normal variance into
// roughness (preventing distant specular shimmer), and averages specular reflectance.
std::vector<uint32_t> normal_map_halved(std::span<const uint32_t> normals, uint32_t width, uint32_t height);

} // namespace scn
