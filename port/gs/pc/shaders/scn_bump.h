// The scene renderer's surface material shader (SCN_BUMP: port/gs/scene/normal_map.h), for program 0x000 (world,
// rigid map objects, items) and program 0x280 (skinned entities, jointed props, gold, held arm/weapon).
// The vertex stage passes smooth per-vertex view-space position, normal, directional + fallback light, baked shading
// luma (multiplied by q for perspective-correct interpolation with gl_Position.w == 1), and the two nearest dynamic
// point lights in view space (flat) for exact per-pixel radial candle/torch/spell lighting across large quads.
// The fragment stage builds a per-pixel Schüler cotangent frame, adds distance-faded sub-texel mineral micro-detail,
// evaluates per-pixel point lights + directional/ambient diffuse relief, and adds per-light GGX specular + restrained
// grazing Fresnel before fog.
// The draw's record: dest_offset.x is the material map's index in the texture table (R=Nx, G=Ny, B=roughness,
// A=specular or per-texel metallic when bit 24 is set); dest_offset.y packs strength in 256ths (bits 0..11),
// material shading profile 0..15 (bits 12..15: 0 dry_stone, 1 wet_stone, 2 wood, 3 metal/rusted_iron, 4 dirt/cloth,
// 5 scales/leather), uniform metallic weight (bits 16..23), alpha_is_metallic (bit 24), bump_active (bit 25),
// diagnostic view mode 0..7 (bits 26..28: 1 light source, 2 normals, 3 roughness, 4 specular reflectance,
// 5 specular light, 6 metallic, 7 vertex colour + lighting), and shading-derived light enable (bit 29).
float bump_luma(vec3 c) {
    return dot(c, vec3(0.299, 0.587, 0.114));
}

#ifdef PCR_STAGE_VERTEX
layout(location = 6) noperspective out vec4 v_bump_pos;   // (xyz: view-space pos * q; w: q)
layout(location = 7) noperspective out vec4 v_bump_nrm;   // (xyz: view-space normal * q; w: baked shade luma * q)
layout(location = 8) noperspective out vec4 v_bump_light; // (xyz: view-space dir+fill light * q; w: dir share * q)
layout(location = 9) noperspective out vec4 v_bump_base;  // (xyz: vertex lighting without pt0/pt1 in col/128 * q; w: pt_decomp * q)
layout(location = 15) flat out vec4 v_bump_pt0;           // (xyz: view-space point light 0 pos; w: inv_r2, 0 if none)
layout(location = 16) flat out vec4 v_bump_pt1;           // (xyz: view-space point light 1 pos; w: inv_r2, 0 if none)
layout(location = 17) flat out uvec4 v_bump_pt_col;       // (packed half-float RGB for pt0 and pt1 in col/128 units)

void bump_vertex_neutral() {
    v_bump_pos = vec4(0.0, 0.0, 1.0, 1.0);
    v_bump_nrm = vec4(0.0, 0.0, -1.0, 0.0);
    v_bump_light = vec4(0.0, 0.0, -1.0, 0.0);
    v_bump_base = vec4(0.0);
    v_bump_pt0 = vec4(0.0);
    v_bump_pt1 = vec4(0.0);
    v_bump_pt_col = uvec4(0u);
}

uvec4 bump_pack_pt_cols(vec3 c0, vec3 c1) {
    return uvec4(packHalf2x16(c0.rg), packHalf2x16(vec2(c0.b, c1.r)), packHalf2x16(c1.gb), 0u);
}

#ifdef SCN_BUMP_280
vec3 bump_unproj_280(vec4 c, float cx, float cy, float inv_sx, float inv_sy) {
    return vec3((c.x - cx * c.w) * inv_sx, (c.y - cy * c.w) * inv_sy, c.w);
}

// Program 0x280 (skinned models: entities, jointed props, gold, held arm/weapon) view-space frame & light direction.
// Recovers view * model directly from vertex[s] and screen (zero extra fields in Vu1Record280).
void bump_vertex_280(uint slot, uint record, uvec4 rgba, float q, bool moving) {
    int s = vertex_set(slot);
    vec3 pos_m = qf(slot, 0u).xyz;
    vec3 n_raw = qf(slot, 1u).xyz;
    float n_len2 = dot(n_raw, n_raw);
    vec3 n_m = n_len2 > 0.0 ? n_raw * inversesqrt(n_len2) : vec3(0.0, -1.0, 0.0);

    mat4 dirs = draws[record].light_dir[s], cols = draws[record].light_col;
    vec3 light_m = vec3(0.0);
    vec3 light_rgb = vec3(0.0);
    float game = 0.0;
    for (int k = 0; k < 3; k++) {
        vec3 to = vec3(dirs[0][k], dirs[1][k], dirs[2][k]);
        float tlen2 = dot(to, to);
        if (tlen2 > 1e-12) {
            vec3 dir = to * inversesqrt(tlen2);
            float ndl_k = max(dot(n_m, dir), 0.0);
            vec3 lc = max(cols[k].rgb, vec3(0.0)) * ndl_k;
            float w = bump_luma(lc);
            if (w > 0.0) {
                light_m += dir * w;
                light_rgb += lc;
                game += w;
            }
        }
    }

    mat4 vm = draws[record].vertex[s];
    mat4 scr = draws[record].screen;
    float inv_sx = abs(scr[0].x) > 1e-6 ? 1.0 / scr[0].x : 1.0;
    float inv_sy = abs(scr[1].y) > 1e-6 ? 1.0 / scr[1].y : 1.0;
    float cx = scr[2].x, cy = scr[2].y;
    mat3 mv3 = mat3(bump_unproj_280(vm[0], cx, cy, inv_sx, inv_sy),
                    bump_unproj_280(vm[1], cx, cy, inv_sx, inv_sy),
                    bump_unproj_280(vm[2], cx, cy, inv_sx, inv_sy));
    vec3 mv_t = bump_unproj_280(vm[3], cx, cy, inv_sx, inv_sy);

    // Extract the first 2 dynamic point lights consistently across all vertices of the draw so they can be subtracted
    // cleanly from vertex lighting (vc_base) and evaluated radially per pixel without triangle-edge seams
    int ps = mesh.q[slot * 4u + 4u].y != 0 ? 4 : 0;
    vec4 pt0 = vec4(0.0), pt1 = vec4(0.0);
    vec3 pc0 = vec3(0.0), pc1 = vec3(0.0);
    vec3 pt_vert_sub = vec3(0.0);
    float pt_decomp = 0.0;
    int flags = draws[record].info.y;
    bool move_pt = moving && (flags & ND_C_EYE) == 0;
    int pt_count = min(draws[record].info.x, 2);
    for (int l = 0; l < pt_count; l++) {
        vec4 ppos = draws[record].point_pos[ps + l];
        float inv_r2 = draws[record].point_pos[l].w;
        vec3 pcol_raw = max(draws[record].point_col[l].rgb, vec3(0.0));
        vec3 pc_l = pcol_raw / 128.0;
        if (inv_r2 > 0.0 && bump_luma(pc_l) > 1e-4) {
            vec3 to = ppos.xyz - pos_m;
            float att_v = max(1.0 - dot(to, to) * inv_r2, 0.0);
            pt_vert_sub += pcol_raw * att_v;
            pt_decomp = 1.0;
            vec3 pv = mv3 * ppos.xyz + mv_t;
            if (move_pt) {
                pv += vec3(dot(pic.move[0].xyz, pv) + pic.move[0].w, dot(pic.move[1].xyz, pv) + pic.move[1].w,
                           dot(pic.move[2].xyz, pv) + pic.move[2].w);
            }
            if (l == 0) {
                pt0 = vec4(pv, inv_r2); pc0 = pc_l;
            } else {
                pt1 = vec4(pv, inv_r2); pc1 = pc_l;
            }
        }
    }
    vec3 vc_base = max(vec3(rgba.rgb) - pt_vert_sub, vec3(0.0)) / 128.0;

    vec3 pos_v = mv3 * pos_m + mv_t;
    vec3 n_v = mv3 * n_m;
    float nv_len2 = dot(n_v, n_v);
    n_v = nv_len2 > 1e-12 ? n_v * inversesqrt(nv_len2) : vec3(0.0, 0.0, -1.0);

    vec3 l_v = mv3 * light_m;
    // Balanced three-quarter overhead fill when directional game lights are weak
    vec3 up_v = vec3(0.46, -0.76, 0.46);
    up_v -= n_v * dot(n_v, up_v);
    float up_len2 = dot(up_v, up_v);
    vec3 fallback_v = up_len2 > 1e-6 ? normalize(n_v * 0.88 + up_v * inversesqrt(up_len2) * 1.00) : n_v;
    float other = max(0.30 - game, 0.0);
    l_v += fallback_v * other;
    float share = game / max(game + other, 1e-6);

    if (moving) {
        vec3 dm = vec3(dot(pic.move[0].xyz, pos_v) + pic.move[0].w, dot(pic.move[1].xyz, pos_v) + pic.move[1].w,
                       dot(pic.move[2].xyz, pos_v) + pic.move[2].w);
        if ((flags & ND_C_MODEL) != 0) {
            vec3 e = between_move(draws[record].bt[s], qf(slot, 0u), pic.zt.w);
            dm = (flags & ND_C_EYE) != 0 ? e : dm + vec3(dot(pic.mid[0].xyz, e), dot(pic.mid[1].xyz, e), dot(pic.mid[2].xyz, e));
        }
        pos_v += dm;
        if ((flags & ND_C_EYE) == 0) {
            n_v += vec3(dot(pic.move[0].xyz, n_v), dot(pic.move[1].xyz, n_v), dot(pic.move[2].xyz, n_v));
            l_v += vec3(dot(pic.move[0].xyz, l_v), dot(pic.move[1].xyz, l_v), dot(pic.move[2].xyz, l_v));
        }
    }
    nv_len2 = dot(n_v, n_v);
    n_v = nv_len2 > 1e-12 ? n_v * inversesqrt(nv_len2) : vec3(0.0, 0.0, -1.0);
    float lv_len2 = dot(l_v, l_v);
    l_v = lv_len2 > 1e-12 ? l_v * inversesqrt(lv_len2) : n_v;

    float shade = bump_luma(vec3(rgba.rgb)) / 255.0;
    v_bump_pos = vec4(pos_v * q, q);
    v_bump_nrm = vec4(n_v * q, shade * q);
    v_bump_light = vec4(l_v * q, share * q);
    v_bump_base = vec4(vc_base * q, pt_decomp * q);
    v_bump_pt0 = pt0;
    v_bump_pt1 = pt1;
    v_bump_pt_col = bump_pack_pt_cols(pc0, pc1);
}
#else
// Program 0x000 (world, rigid map objects, items) per-vertex view-space frame, directional fill, base vertex lighting,
// and dynamic point lights (first 2 decomposed out of vc_base for exact per-pixel radial diffuse + specular).
void bump_vertex(uint at, uint c_at, uint record, uvec4 rgba, float q, bool moving) {
    vec3 pos_m = vec3(mesh.q[at * 4u].xyz);
    vec3 n_raw = vec3(mesh.q[at * 4u + 1u].xyz);
    float n_len2 = dot(n_raw, n_raw);
    vec3 n_m = n_len2 > 0.0 ? n_raw * inversesqrt(n_len2) : vec3(0.0, -1.0, 0.0);

    mat4 dirs = draws[record].light_dir, cols = draws[record].light_col;
    vec3 light_m = vec3(0.0);
    float game = 0.0;
    for (int k = 0; k < 3; k++) {
        vec3 to = vec3(dirs[0][k], dirs[1][k], dirs[2][k]);
        float tlen2 = dot(to, to);
        if (tlen2 > 1e-12) {
            vec3 dir = to * inversesqrt(tlen2);
            float ndl_k = max(dot(n_m, dir), 0.0);
            vec3 lc = max(cols[k].rgb, vec3(0.0)) * ndl_k;
            float w = bump_luma(lc);
            if (w > 0.0) {
                light_m += dir * w;
                game += w;
            }
        }
    }

    // Balanced three-quarter overhead fill (game Y is down) in model space so both vertical & horizontal joints read
    mat3 model3 = mat3(draws[record].model);
    vec3 up_m = transpose(model3) * vec3(0.46, -0.76, 0.46);
    up_m -= n_m * dot(n_m, up_m);
    float up_len2 = dot(up_m, up_m);
    vec3 fallback_m = up_len2 > 1e-6 ? normalize(n_m * 0.88 + up_m * inversesqrt(up_len2) * 1.00) : n_m;
    float other = max(0.30 - game, 0.0);
    light_m += fallback_m * other;
    float share = game / max(game + other, 1e-6);
    float l_len2 = dot(light_m, light_m);
    light_m = l_len2 > 1e-12 ? light_m * inversesqrt(l_len2) : n_m;

    // Transform into view space (camera at origin, looking along +Z)
    mat4 mv = draws[record].view * draws[record].model;
    mat3 mv3 = mat3(mv);
    vec3 pos_v = (mv * vec4(pos_m, 1.0)).xyz;
    vec3 n_v = mv3 * n_m;
    vec3 l_v = mv3 * light_m;

    // Extract the first 2 dynamic point lights consistently across every vertex of the draw so candles/torches/spells
    // illuminate large world quads radially per pixel without Gouraud vertex facets or triangle-edge seams.
    vec4 pt0 = vec4(0.0), pt1 = vec4(0.0);
    vec3 pc0 = vec3(0.0), pc1 = vec3(0.0);
    float pt_decomp = 0.0;
    int flags = draws[record].info.w;
    bool move_pt = moving && (flags & ND_C_EYE) == 0;
    int pt_n = min(draws[record].info.x, 4);
    for (int l = 0; l < min(pt_n, 2); l++) {
        vec4 ppos = draws[record].point_pos[l];
        vec3 pc_l = max(draws[record].point_col[l].rgb, vec3(0.0)) / 128.0;
        if (ppos.w > 0.0 && bump_luma(pc_l) > 1e-4) {
            pt_decomp = 1.0;
            vec3 pv = (mv * vec4(ppos.xyz, 1.0)).xyz;
            if (move_pt) {
                pv += vec3(dot(pic.move[0].xyz, pv) + pic.move[0].w, dot(pic.move[1].xyz, pv) + pic.move[1].w,
                           dot(pic.move[2].xyz, pv) + pic.move[2].w);
            }
            if (l == 0) {
                pt0 = vec4(pv, ppos.w); pc0 = pc_l;
            } else {
                pt1 = vec4(pv, ppos.w); pc1 = pc_l;
            }
        }
    }

    // Exact vertex lighting WITHOUT pt0/pt1 (exact even where rgba clamped at 255 at a candle vertex; keeps any 3rd/4th
    // point light in vc_base so no light is ever dropped)
    vec3 vc_base = vec3(rgba.rgb) / 128.0;
    if (pt_decomp > 0.5) {
        vec3 nc = vec3(mesh.q[c_at * 4u + 1u].xyz) / 4096.0;
        vec3 cc = vec3(mesh.q[c_at * 4u + 3u].rgb);
        vec3 dots = max(dirs[0].xyz * nc.x + dirs[1].xyz * nc.y + dirs[2].xyz * nc.z, vec3(0.0));
        vec3 lit = cols[0].rgb * dots.x + cols[1].rgb * dots.y + cols[2].rgb * dots.z + cols[3].rgb;
        vec3 base = clamp(lit * cc, vec3(0.0), vec3(255.0));
        vec3 pc_pos = vec3(mesh.q[c_at * 4u].xyz);
        for (int l = 2; l < pt_n; l++) {
            vec4 ppos = draws[record].point_pos[l];
            vec3 dd = ppos.xyz - pc_pos;
            float att_v = max(1.0 - dot(dd, dd) * ppos.w, 0.0);
            base = min(base + max(draws[record].point_col[l].rgb, vec3(0.0)) * att_v, vec3(255.0));
        }
        vc_base = base / 128.0;
    }

    if (moving) {
        // Apply the interpolated picture-between camera and object/model motion (vu1_000_maths.h's picture_move)
        vec3 dm = vec3(dot(pic.move[0].xyz, pos_v) + pic.move[0].w, dot(pic.move[1].xyz, pos_v) + pic.move[1].w,
                       dot(pic.move[2].xyz, pos_v) + pic.move[2].w);
        if ((flags & ND_C_OBJ) != 0) {
            vec3 e = -draws[record].obj.xyz + draws[record].obj.xyz * pic.zt.z;
            dm += vec3(dot(pic.mid[0].xyz, e), dot(pic.mid[1].xyz, e), dot(pic.mid[2].xyz, e));
        }
        if ((flags & ND_C_MODEL) != 0) {
            vec3 e = between_move(draws[record].bt, vec4(mesh.q[at * 4u]), pic.zt.w);
            dm = (flags & ND_C_EYE) != 0 ? e : dm + vec3(dot(pic.mid[0].xyz, e), dot(pic.mid[1].xyz, e), dot(pic.mid[2].xyz, e));
        }
        pos_v += dm;
        if ((flags & ND_C_EYE) == 0) {
            n_v += vec3(dot(pic.move[0].xyz, n_v), dot(pic.move[1].xyz, n_v), dot(pic.move[2].xyz, n_v));
            l_v += vec3(dot(pic.move[0].xyz, l_v), dot(pic.move[1].xyz, l_v), dot(pic.move[2].xyz, l_v));
        }
    }
    float nv_len2 = dot(n_v, n_v);
    n_v = nv_len2 > 1e-12 ? n_v * inversesqrt(nv_len2) : vec3(0.0, 0.0, -1.0);
    float lv_len2 = dot(l_v, l_v);
    l_v = lv_len2 > 1e-12 ? l_v * inversesqrt(lv_len2) : n_v;

    float shade = bump_luma(vec3(rgba.rgb)) / 255.0;
    v_bump_pos = vec4(pos_v * q, q);
    v_bump_nrm = vec4(n_v * q, shade * q);
    v_bump_light = vec4(l_v * q, share * q);
    v_bump_base = vec4(vc_base * q, pt_decomp * q);
    v_bump_pt0 = pt0;
    v_bump_pt1 = pt1;
    v_bump_pt_col = bump_pack_pt_cols(pc0, pc1);
}
#endif
#else
layout(location = 6) noperspective in vec4 v_bump_pos;
layout(location = 7) noperspective in vec4 v_bump_nrm;
layout(location = 8) noperspective in vec4 v_bump_light;
layout(location = 9) noperspective in vec4 v_bump_base;
layout(location = 15) flat in vec4 v_bump_pt0;
layout(location = 16) flat in vec4 v_bump_pt1;
layout(location = 17) flat in uvec4 v_bump_pt_col;

// Analytic-gradient 2D hash noise for sub-texel stone/mineral micro-detail (zero texture fetches, distance-faded)
float bump_hash(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p.yx + 34.53);
    return fract(p.x * p.y);
}

vec2 bump_noise_grad(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    vec2 du = 6.0 * f * (1.0 - f);
    float a = bump_hash(i);
    float b = bump_hash(i + vec2(1.0, 0.0));
    float c = bump_hash(i + vec2(0.0, 1.0));
    float d = bump_hash(i + vec2(1.0, 1.0));
    return vec2(mix(b - a, d - c, u.y), mix(c - a, d - b, u.x)) * du;
}

// Qualitative Oren-Nayar rough diffuse (back-scattering chalky stone, rust, and dirt; zero trig ops)
float bump_oren_nayar(vec3 L, vec3 V, float ndl, float ndv, float rough) {
    float s2 = rough * rough;
    float A = 1.0 - 0.5 * (s2 / (s2 + 0.33));
    float B = 0.45 * (s2 / (s2 + 0.09));
    float s = dot(L, V) - ndl * ndv;
    float t = s > 0.0 ? max(ndl, ndv) : 1.0;
    return ndl * max(A + B * (s / max(t, 1e-4)), 0.0);
}

vec3 bump_ggx(vec3 Nw, vec3 V, vec3 L, vec3 f0, float ndv, float a2, float k) {
    float ndl = max(dot(Nw, L), 0.0);
    if (ndl <= 0.0) {
        return vec3(0.0);
    }
    vec3 H = normalize(L + V);
    float ndh = max(dot(Nw, H), 0.0);
    float vdh = max(dot(V, H), 0.0);
    float denom = ndh * ndh * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159265 * denom * denom);
    float gv = ndv / (ndv * (1.0 - k) + k);
    float gl = ndl / (ndl * (1.0 - k) + k);
    float vis = (gv * gl) / max(4.0 * ndl * ndv, 0.001);
    vec3 F = f0 + (vec3(1.0) - f0) * pow(1.0 - vdh, 5.0);
    return D * vis * F * ndl;
}

// c: modulated diffuse colour before fog; vc: vertex lighting colour (128 = 1.0x); albedo: unlit texture colour;
// uv/dx/dy in texels
uvec3 bumped(uvec3 c, uvec3 vc, uvec3 albedo, vec2 uv, vec2 dx, vec2 dy) {
    int show = (pc.dest_offset.y >> 26) & 7;
    if (show == 7) {
        return min((vc * 255u) >> 7, uvec3(255u));
    }

    float inv_q = 1.0 / max(abs(v_bump_pos.w), 1e-12);
    vec3 P = v_bump_pos.xyz * inv_q;
    vec3 N = v_bump_nrm.xyz * inv_q;
    float n_len2 = dot(N, N);
    N = n_len2 > 1e-12 ? N * inversesqrt(n_len2) : vec3(0.0, 0.0, -1.0);
    float shade = v_bump_nrm.w * inv_q;
    vec3 L_dir = v_bump_light.xyz * inv_q;
    float l_len2 = dot(L_dir, L_dir);
    L_dir = l_len2 > 1e-12 ? L_dir * inversesqrt(l_len2) : N;
    float game_share = clamp(v_bump_light.w * inv_q, 0.0, 1.0);

    // Evaluate up to 2 dynamic point lights per pixel in view space so candles/torches/spells radiate outward across
    // large world quads instead of being sampled only at distant quad corners
    vec3 pt_pos[2] = vec3[2](v_bump_pt0.xyz, v_bump_pt1.xyz);
    float pt_inv_r2[2] = float[2](v_bump_pt0.w, v_bump_pt1.w);
    vec2 pt_rg0 = unpackHalf2x16(v_bump_pt_col.x);
    vec2 pt_b0r1 = unpackHalf2x16(v_bump_pt_col.y);
    vec2 pt_gb1 = unpackHalf2x16(v_bump_pt_col.z);
    vec3 pt_col[2] = vec3[2](vec3(pt_rg0, pt_b0r1.x), vec3(pt_b0r1.y, pt_gb1));

    vec3 pt_L_sum = vec3(0.0);
    float pt_w_sum = 0.0;
    vec3 pt_L[2];
    vec3 pt_rad[2];
    float pt_active[2];
    for (int i = 0; i < 2; i++) {
        pt_L[i] = N;
        pt_rad[i] = vec3(0.0);
        pt_active[i] = 0.0;
        if (pt_inv_r2[i] > 0.0) {
            vec3 to_pt = pt_pos[i] - P;
            float d2 = dot(to_pt, to_pt);
            // Broad windowed inverse-square C1 falloff (zero slope at ~1.89*R): intimate warm core near the flame with
            // a wide, gentle outer wash matching the broad room cast of KF4's vertex-interpolated candles/torches
            float u = d2 * pt_inv_r2[i];
            float win = max(1.0 - u * 0.28, 0.0);
            float att = (win * win) / (1.0 + 1.45 * u);
            if (att > 0.0 && d2 > 1e-6) {
                vec3 lp = to_pt * inversesqrt(d2);
                vec3 rad = pt_col[i] * att;
                float w = bump_luma(rad);
                if (w > 1e-4 && dot(N, lp) > -0.15) {
                    pt_L[i] = lp;
                    pt_rad[i] = rad;
                    pt_active[i] = 1.0;
                    pt_L_sum += lp * w;
                    pt_w_sum += w;
                }
            }
        }
    }
    float pt_share = clamp(pt_w_sum / (pt_w_sum + 0.16), 0.0, 1.0);
    vec3 L = L_dir;
    if (pt_w_sum > 1e-4) {
        vec3 pt_dir = pt_L_sum * inversesqrt(max(dot(pt_L_sum, pt_L_sum), 1e-12));
        L = normalize(mix(L_dir, pt_dir, pt_share));
        game_share = max(game_share, pt_share);
    }

    vec3 V = normalize(-P);
    vec3 dp1 = dFdx(P);
    vec3 dp2 = dFdy(P);

    // Optional smooth shading-gradient light (bit 29)
    float shade_share = 0.0;
    if ((pc.dest_offset.y & (1 << 29)) != 0) {
        float ds1 = dFdx(shade);
        float ds2 = dFdy(shade);
        vec3 e1 = dp1 - N * dot(N, dp1);
        vec3 e2 = dp2 - N * dot(N, dp2);
        float a11 = dot(e1, e1), a22 = dot(e2, e2), a12 = dot(e1, e2);
        float gdet = a11 * a22 - a12 * a12;
        if (gdet > 1e-12) {
            vec3 grad = ((a22 * ds1 - a12 * ds2) * e1 + (a11 * ds2 - a12 * ds1) * e2) / gdet;
            vec3 rel = grad * (500.0 / (shade + 0.08));
            float rlen = length(rel);
            vec3 tilt = rel / (1.0 + rlen / 1.15);
            shade_share = clamp(rlen / (1.0 + rlen), 0.0, 1.0);
            vec3 L_shade = normalize(N + tilt);
            L = normalize(mix(L, L_shade, shade_share * (1.0 - 0.5 * game_share)));
        }
    }
    // Keep L comfortably above the surface plane so diffuse ratio stays bounded
    float nl_base = dot(N, L);
    if (nl_base < 0.36) {
        vec3 lt = L - N * nl_base;
        float lt2 = dot(lt, lt);
        L = lt2 > 1e-12 ? normalize(N * 0.36 + lt * (sqrt(1.0 - 0.36 * 0.36) * inversesqrt(lt2))) : N;
    }

    if (show == 1) {
        if (shade_share > 0.05) {
            float b = shade_share * (1.0 - 0.5 * game_share);
            return uvec3(uint((1.0 - game_share) * (1.0 - b) * 255.0), uint(game_share * (1.0 - b) * 255.0),
                         uint(b * 255.0));
        }
        return uvec3(uint((1.0 - game_share) * 255.0), uint(game_share * 255.0), 0u);
    }

    vec2 size = vec2(sampled_size());
    uint at = uint(pc.dest_offset.x);
#ifdef PCR_MOLTENVK
    vec4 t = textureGrad(sampler2D(u_table[nonuniformEXT(at)], u_samplers[PCR_SAMPLER_AT]), uv / size, dx / size,
                         dy / size);
#else
    vec4 t = textureGrad(sampler2D(u_table[at], u_samplers[PCR_SAMPLER_AT]), uv / size, dx / size, dy / size);
#endif
    vec2 nxy = (t.xy * 255.0 - 128.0) / 127.0;
    float nz = sqrt(max(1.0 - dot(nxy, nxy), 0.0));
    float strength = float(pc.dest_offset.y & 0xFFF) / 256.0;
    int profile = (pc.dest_offset.y >> 12) & 0xF;
    vec3 n_ts = normalize(vec3(nxy * strength, nz));
    float roughness = t.b;
    bool alpha_is_metallic = (pc.dest_offset.y & (1 << 24)) != 0;
    // In alpha_is_metallic mode, attenuate dielectric specular by roughness so rough non-metallic regions (rust,
    // wood staves) stay dead-matte while smooth dielectrics remain responsive.
    float specular = alpha_is_metallic ? 0.5 * clamp(1.0 - 0.70 * roughness, 0.10, 1.0) : t.a;
    float metallic = alpha_is_metallic ? t.a : float((pc.dest_offset.y >> 16) & 0xFF) / 255.0;

    // Distance-faded, profile-specific micro-detail normal overlay (zero texture fetches, fades before mip 1 so
    // distant surfaces never shimmer): mineral grit for dry stone, elongated fibers for wood, hammered iron vs.
    // powdery rust grit for metal, subtle pores for scales, muted under wet clearcoat film.
    float texel_step = max(length(dx), length(dy));
    float detail_fade = 1.0 - smoothstep(0.35, 1.15, texel_step);
    if (detail_fade > 0.005 && strength > 0.0) {
        float detail_mask = (1.0 - smoothstep(0.86, 0.97, roughness)) * min(strength, 1.4);
        float prof_amp = profile == 1 ? 0.05 : profile == 4 ? 0.06 : profile == 5 ? 0.10 : 0.09;
        if (profile == 3) {
            // Bare metal gets subtle hammered texture; non-metallic rust keeps coarser matte oxide grit
            prof_amp = mix(0.11, 0.07 * (1.0 - 0.6 * (1.0 - roughness)), metallic);
            detail_mask = min(strength, 1.4);
        }
        float detail_amp = detail_fade * detail_mask * prof_amp;
        if (detail_amp > 0.002) {
            vec2 dg;
            if (profile == 2) {
                // Elongated anisotropic wood-fiber grain
                dg = bump_noise_grad(uv * vec2(0.55, 1.90)) + 0.35 * bump_noise_grad(uv * vec2(1.20, 3.20));
            } else if (profile == 5) {
                dg = bump_noise_grad(uv * 1.35) + 0.35 * bump_noise_grad(uv * 2.40);
            } else {
                dg = bump_noise_grad(uv * 0.95) + 0.40 * bump_noise_grad(uv * 1.85);
            }
            n_ts = normalize(vec3(n_ts.xy + dg * detail_amp, n_ts.z));
        }
    }

    if (show == 2) {
        return uvec3(clamp(n_ts * 0.5 + 0.5, 0.0, 1.0) * 255.0 + 0.5);
    }
    if (show == 3) {
        return uvec3(uint(clamp(roughness, 0.0, 1.0) * 255.0 + 0.5));
    }
    if (show == 4) {
        return uvec3(uint(clamp(specular, 0.0, 1.0) * 255.0 + 0.5));
    }
    if (show == 6) {
        return uvec3(uint(clamp(metallic, 0.0, 1.0) * 255.0 + 0.5));
    }

    // Per-pixel tangent basis (Schüler's cotangent frame in view space): avoids 1/det blowups and preserves handedness
    // under mirrored UVs and screen-axis orientation
    vec2 duv1 = dx / size;
    vec2 duv2 = dy / size;
    vec3 dp2perp = cross(dp2, N);
    vec3 dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float invmax = max(dot(T, T), dot(B, B));
    vec3 Nw = N;
    if (invmax > 1e-20) {
        float handedness = dot(N, cross(dp1, dp2)) < 0.0 ? -1.0 : 1.0;
        float scale = handedness * inversesqrt(invmax);
        Nw = normalize(T * (n_ts.x * scale) + B * (n_ts.y * scale) + N * n_ts.z);
    }

    // 1. Profile-aware diffuse lighting: Oren-Nayar rough diffuse for dry stone, dirt, and oxide rust; soft wrapped
    // diffuse for scales/leather; wet porosity darkening for wet_stone; conductor diffuse suppression for metal.
    // Dynamic point lights are decomposed out of MODULATE draws for smooth radial lighting + raking mortar shadows.
    vec3 albedo_srgb = vec3(albedo) / 255.0;
    float ndv = max(dot(Nw, V), 0.02);
    float ndv_flat = max(dot(N, V), 0.02);
    float micro_ao = mix(mix(1.02, 0.85, smoothstep(0.78, 0.96, roughness)), 1.0, metallic);
    float metal_diff_scale = 1.0 - (profile == 3 ? 0.72 : 0.65) * metallic * (1.0 - 0.30 * roughness);
    if (profile == 1) {
        // Wet stone porosity absorbs slightly more diffuse light on smooth wet areas
        metal_diff_scale *= mix(1.0, 0.84, clamp(1.0 - roughness, 0.0, 1.0));
    }
    float cavity = mix(smoothstep(0.64, 0.92, roughness), 0.0, metallic);

    // Oren-Nayar roughness weight: active on dry_stone (0), dirt (4), and non-metallic rust in metal (3)
    float on_rough = (profile == 0 || profile == 4) ? roughness
                   : (profile == 3)                 ? roughness * (1.0 - metallic)
                                                    : 0.0;

    vec3 vc_base = max(v_bump_base.xyz * inv_q, vec3(0.0));
    float pt_decomp = v_bump_base.w * inv_q;
    bool is_modulate = ((pc.flags >> PCR_F_TFX_SHIFT) & 3u) == 0u;

    vec3 diff_srgb;
    if (is_modulate && pt_decomp > 0.5) {
        float ndl_dir_flat = max(dot(N, L_dir), 0.34);
        float ndl_dir_bump = max(dot(Nw, L_dir), 0.0);
        if (profile == 5) {
            ndl_dir_flat = (ndl_dir_flat + 0.18) / 1.18;
            ndl_dir_bump = (ndl_dir_bump + 0.18) / 1.18;
        } else if (on_rough > 0.05) {
            ndl_dir_flat = max(bump_oren_nayar(L_dir, V, ndl_dir_flat, ndv_flat, on_rough), 0.20);
            ndl_dir_bump = bump_oren_nayar(L_dir, V, ndl_dir_bump, ndv, on_rough);
        }
        float base_ratio = clamp(ndl_dir_bump / ndl_dir_flat, 0.44, 1.48);
        vec3 lit_total = vc_base * (base_ratio * micro_ao);

        for (int i = 0; i < 2; i++) {
            if (pt_active[i] > 0.5) {
                float ndl_geom = max(dot(N, pt_L[i]), 0.0);
                float ndl_pt = max(dot(Nw, pt_L[i]), 0.0);
                float pt_diff_w = profile == 5 ? (ndl_pt + 0.16) / 1.16
                                : on_rough > 0.05 ? bump_oren_nayar(pt_L[i], V, ndl_pt, ndv, on_rough * 0.70)
                                                  : ndl_pt;
                float raking_occ = mix(1.0, smoothstep(0.05, 0.78, ndl_geom), cavity * 0.80);
                float pt_term = pt_diff_w * (0.94 * raking_occ) + 0.18 * smoothstep(-0.15, 0.55, ndl_geom) * micro_ao;
                lit_total += pt_rad[i] * pt_term;
            }
        }
        diff_srgb = clamp(albedo_srgb * lit_total * metal_diff_scale, 0.0, 1.0);
    } else {
        float ndl_flat = max(dot(N, L), 0.34);
        float ndl_bump = max(dot(Nw, L), 0.0);
        if (profile == 5) {
            ndl_flat = (ndl_flat + 0.18) / 1.18;
            ndl_bump = (ndl_bump + 0.18) / 1.18;
        } else if (on_rough > 0.05) {
            ndl_flat = max(bump_oren_nayar(L, V, ndl_flat, ndv_flat, on_rough), 0.20);
            ndl_bump = bump_oren_nayar(L, V, ndl_bump, ndv, on_rough);
        }
        float diff_ratio = clamp(ndl_bump / ndl_flat, 0.42, 1.52);
        diff_srgb = clamp(vec3(c) * (diff_ratio * micro_ao * metal_diff_scale) / 255.0, 0.0, 1.0);
    }

    // 2. Profile-aware display-space specular (KF4 / Demon's Souls no-gamma pipeline; SHOW=5 matches final 1-to-1):
    // Dry stone/rust/dirt stay genuinely matte under outdoor directional sky light (preventing melted-plastic ridges),
    // while close point lights catch crisp warm mineral edge glints, wet_stone adds a thin low-roughness water film,
    // wood uses warm albedo-tinted satin, metal uses conductor Fresnel + dead-matte rust, and scales use waxy sheen.
    vec3 spec_srgb = vec3(0.0);
    if (profile != 4) {
        float a = max(roughness * roughness, 0.04);
        float a2 = a * a;
        float k = (roughness + 1.0);
        k = (k * k) * 0.125;

        float one_minus_r = clamp(1.0 - roughness, 0.0, 1.0);
        vec3 albedo_hue = clamp(albedo_srgb / max(bump_luma(albedo_srgb), 0.08), vec3(0.5), vec3(1.6));

        // Base dielectric F0 (tightly gated by smoothness so rough dry stone stays matte under sky light)
        float dielec_f0_s = 0.24 * specular * (0.12 + 0.88 * one_minus_r * one_minus_r);
        vec3 dielec_f0 = vec3(dielec_f0_s);
        if (profile == 2) {
            dielec_f0 *= mix(vec3(1.0), albedo_hue, 0.65); // warm wood-tinted satin
        } else if (profile == 5) {
            dielec_f0 *= mix(vec3(1.0), albedo_hue, 0.45); // organic waxy leather/scales
        } else if (profile == 3) {
            // In metal/rusted_iron profile, non-metallic pixels are dry powdery oxide rust (zero plastic shine)
            dielec_f0 = vec3(0.0);
        }
        vec3 metal_f0 = clamp(albedo_srgb * 0.85 + vec3(0.10), vec3(0.0), vec3(0.95));
        vec3 f0 = mix(dielec_f0, metal_f0, metallic);

        float smooth_d = one_minus_r * one_minus_r * one_minus_r;
        float smooth_m = one_minus_r * one_minus_r;
        float graze = pow(1.0 - ndv, 4.0);
        vec3 f_dielectric_rim = (f0 + (max(vec3(one_minus_r), f0) - f0) * graze) *
                                mix(vec3(1.0), albedo_hue, smoothstep(0.42, 0.85, roughness) * 0.60);
        vec3 f_metal_rim = f0 * (0.16 + 0.84 * graze) + max(vec3(one_minus_r) - f0, vec3(0.0)) * (graze * 0.35);
        float rim_d_mul = profile == 0 ? 0.08 : profile == 3 ? 0.0 : profile == 5 ? 0.22 : 0.14;
        vec3 rim_spec = mix(f_dielectric_rim * (specular * rim_d_mul) * smooth_d, f_metal_rim * 0.32 * smooth_m, metallic);

        // Separate directional sky specular vs. pinpoint firelight specular per material profile:
        // Dry stone under overcast sky (profile 0) stays chalky/matte (0.18x), while metals (1.25x), scales (0.65x),
        // and wet clearcoat catch real directional reflections.
        float dir_d_mul = profile == 0 ? 0.18 : profile == 1 ? 0.45 : profile == 2 ? 0.38 : profile == 5 ? 0.65 : 0.0;
        float pt_d_mul = profile == 0 ? 9.00 : profile == 1 ? 5.50 : profile == 2 ? 4.20 : profile == 5 ? 4.80 : 0.0;
        float dir_mul = mix(dir_d_mul, 1.25, metallic);
        float pt_mul = mix(pt_d_mul, 5.50, metallic);

        vec3 base_lit = (is_modulate && pt_decomp > 0.5) ? clamp(vc_base, 0.0, 1.5) : clamp(vec3(vc) / 128.0, 0.0, 1.5);
        vec3 dir_spec = bump_ggx(Nw, V, L_dir, f0, ndv, a2, k);
        spec_srgb = base_lit * (dir_spec * dir_mul + rim_spec);

        // Wet-stone clearcoat lobe (thin low-roughness water film over rough stone underneath)
        float coat_mask = profile == 1 ? (1.0 - 0.65 * cavity) : 0.0;
        if (coat_mask > 0.01) {
            const float a2_coat = 0.038 * 0.038;
            const float k_coat = 0.18;
            vec3 f0_coat = vec3(0.14 * coat_mask);
            spec_srgb += base_lit * bump_ggx(Nw, V, L_dir, f0_coat, ndv, a2_coat, k_coat) * 0.42;
            spec_srgb += base_lit * f0_coat * (graze * 0.32);
        }

        // Exact per-pixel GGX specular from each active dynamic point light (candles, torches, fires, spells)
        for (int i = 0; i < 2; i++) {
            if (pt_active[i] > 0.5) {
                float ndl_geom = max(dot(N, pt_L[i]), 0.0);
                float raking_occ = mix(1.0, smoothstep(0.05, 0.78, ndl_geom), cavity * 0.85);
                // Slightly crisper mineral glint lobe under pinpoint flames on dry stone
                float a_pt = profile == 0 ? max(a * 0.80, 0.03) : a;
                spec_srgb += pt_rad[i] * bump_ggx(Nw, V, pt_L[i], f0, ndv, a_pt * a_pt, k) * (pt_mul * raking_occ);
                if (coat_mask > 0.01) {
                    const float a2_coat = 0.038 * 0.038;
                    const float k_coat = 0.18;
                    spec_srgb += pt_rad[i] * bump_ggx(Nw, V, pt_L[i], vec3(0.16 * coat_mask), ndv, a2_coat, k_coat) *
                                 (1.60 * raking_occ);
                }
            }
        }
        // Soft shoulder so bright torches/metals stay smooth without clipping harshly
        spec_srgb = spec_srgb / (1.0 + spec_srgb * 0.85);
    }

    if (show == 5) {
        return min(uvec3(clamp(spec_srgb, 0.0, 1.0) * 255.0 + 0.5), uvec3(255u));
    }

    vec3 out_srgb = clamp(diff_srgb + spec_srgb, 0.0, 1.0);
    return min(uvec3(out_srgb * 255.0 + 0.5), uvec3(255u));
}
#endif
