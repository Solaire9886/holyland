// Texture-fingerprint material override system and dumper (the scene renderer's KF4_SCN_NORMALS).
//
// Textures are identified by a 64-bit content fingerprint of their decoded level-0 RGBA8 texels and dimensions
// (VRAM-address independent, formatted as 16 lowercase hex digits).
//
// Override directory (KF4_SCN_MAT_DIR, or <data_dir>/materials):
//   - materials.json: per-hash presets ("default", "dry_stone", "stone", "wet_stone", "wood", "metal", "rusted_iron",
//     "dirt", "cloth", "scales", "leather", "emissive") and parameter overrides ("profile", "roughness_bias",
//     "specular_scale", "seam_carve", "normal_strength", "metallic", "alpha_is_metallic", "skip").
//   - Authored sidecar maps (1x, 2x, or 4x the game texture dimensions):
//       <hash>_mat.png or <hash>.png       packed RGBA8 (R=Nx, G=Ny, B=roughness, A=specular or metallic)
//       <hash>_normal.png                  tangent-space normal map (R=Nx, G=Ny)
//       <hash>_roughness.png               grayscale roughness map
//       <hash>_specular.png                grayscale dielectric specular map
//       <hash>_metallic.png                grayscale per-texel metallic map (sets alpha_is_metallic = true)
//
// Texture dumper (KF4_SCN_MAT_DUMP=<dir>):
//   Writes each unique encountered texture once per session as <hash>.png (albedo with expanded GS alpha) and
//   <hash>_mat.png (the resulting packed RGBA8 material map).
#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "normal_map.h"

namespace scn {

// Surface shading profile packed into bits 12..15 of push.dest_offset[1] (zero extra VRAM or push constants).
enum class MaterialProfile : uint8_t {
    dry_stone = 0, // default: Oren-Nayar rough stone/masonry, restrained sky specular, crisp firelight edge glints
    wet_stone = 1, // darkened wet porosity + thin low-roughness water clearcoat lobe
    wood = 2,      // warm albedo-tinted satin sheen + elongated wood-fiber micro-detail
    metal = 3,     // conductor metal on metallic pixels + dead-matte Oren-Nayar oxide on non-metallic rust
    dirt = 4,      // pure Oren-Nayar matte soil/cloth, zero dielectric specular
    scales = 5,    // soft wrapped diffuse + waxy-leathery specular for reptilian scales and leather
};

// Compact per-texture material metadata carried on SampledTexture / BoundTexture into push.dest_offset[1].
struct MaterialShaderParams {
    uint16_t strength_scale_256 = 256; // 256 = 1.0x multiplier on slider strength (packed into 12 bits: 0..4095)
    uint8_t profile = 0;               // MaterialProfile (0..15, packed into bits 12..15)
    uint8_t metallic = 0;              // 0..255 uniform metallic (used when alpha_is_metallic == 0)
    uint8_t alpha_is_metallic = 0;     // 1: material map A channel holds per-texel metallic
};

// Resolved per-texture material rule from preset and/or explicit JSON parameters.
struct MaterialRule {
    MaterialAdjust adjust{};
    float normal_strength = 1.0f;
    float metallic = 0.0f;
    bool alpha_is_metallic = false;
    bool skip = false; // true: disable bump & specular (e.g. emissive lava/runes)
    MaterialProfile profile = MaterialProfile::dry_stone;
};

// Result of MaterialOverrideStore::resolve for one texture.
struct ResolvedMaterial {
    std::vector<uint32_t> texels; // packed RGBA8 level-0 map (empty when skipped or invalid)
    uint32_t width = 0;
    uint32_t height = 0;
    MaterialShaderParams params{};
    bool skipped = false;
    bool overridden = false;
};

// 64-bit content fingerprint of decoded RGBA8 level-0 texels and dimensions.
uint64_t material_fingerprint(std::span<const uint32_t> texels, uint32_t width, uint32_t height);

// Formats a 64-bit fingerprint as 16 lowercase hexadecimal digits.
std::string material_fingerprint_hex(uint64_t fingerprint);

// Parses a 16-character hexadecimal fingerprint string. Returns false if malformed.
bool material_fingerprint_parse(std::string_view hex, uint64_t &out);

// Populates rule defaults for a named preset ("default", "dry_stone", "stone", "wet_stone", "wood", "metal",
// "rusted_iron", "dirt", "cloth", "scales", "leather", "emissive").
bool material_preset_apply(std::string_view name, MaterialRule &rule);

// Parses a material shader profile name ("dry_stone", "wet_stone", "wood", "metal", "dirt", "scales").
bool material_profile_parse(std::string_view name, MaterialProfile &out);

// Compressed RGBA8 PNG I/O (uses miniz from libchdr). Reader supports 8-bit and 16-bit non-interlaced PNGs.
bool material_png_write_rgba(const std::filesystem::path &path, std::span<const uint32_t> rgba, uint32_t width,
                             uint32_t height);
bool material_png_read_rgba(const std::filesystem::path &path, std::vector<uint32_t> &out_rgba, uint32_t &out_w,
                            uint32_t &out_h);

// Startup-scanned override index and session dumper. Owned by Builder (single renderer thread).
class MaterialOverrideStore {
public:
    // Scans materials_dir once (if present) and configures optional dump_dir. Safe to call repeatedly.
    void configure(std::string_view materials_dir, std::string_view dump_dir);

    // True only when at least one override exists or dumping is enabled (zero hashing overhead otherwise).
    bool needs_fingerprint() const {
        return !entries_.empty() || !dump_dir_.empty();
    }

    size_t override_count() const {
        return entries_.size();
    }

    // Resolves the level-0 packed RGBA8 material map and shader parameters for a texture.
    // When skip_unoverridden_cutout is true, non-overridden textures with >= 3% alpha-cutout texels (e.g. foliage
    // cards) are skipped instead of receiving glossy procedural PBR.
    // Dumps <hash>.png and <hash>_mat.png once per unique fingerprint when dump_dir is configured.
    ResolvedMaterial resolve(std::span<const uint32_t> albedo_texels, const HeightMap &map, float base_strength,
                             bool skip_unoverridden_cutout = false);

private:
    struct Entry {
        bool has_rule = false;
        MaterialRule rule{};
        std::filesystem::path packed_mat_path; // <hash>_mat.png (preferred) or <hash>.png
        bool packed_is_explicit_mat = false;
        std::filesystem::path normal_path;     // <hash>_normal.png
        std::filesystem::path roughness_path;  // <hash>_roughness.png
        std::filesystem::path specular_path;   // <hash>_specular.png
        std::filesystem::path metallic_path;   // <hash>_metallic.png

        bool has_any_png() const {
            return !packed_mat_path.empty() || !normal_path.empty() || !roughness_path.empty() ||
                   !specular_path.empty() || !metallic_path.empty();
        }
    };

    void load_manifest(const std::filesystem::path &manifest_path);
    void scan_directory(const std::filesystem::path &dir);
    void dump_texture(uint64_t hash, std::span<const uint32_t> albedo_texels, uint32_t albedo_w, uint32_t albedo_h,
                      const ResolvedMaterial &mat);

    std::unordered_map<uint64_t, Entry> entries_;
    std::filesystem::path dump_dir_;
    bool dump_dir_ready_ = false;
    std::unordered_set<uint64_t> dumped_;
};

// Process-wide materials directory configured before scn_open (KF4_SCN_MAT_DIR takes precedence if set).
void set_default_materials_dir(std::string_view path);
const std::string &default_materials_dir();

} // namespace scn
