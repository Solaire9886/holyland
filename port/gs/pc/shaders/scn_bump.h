// The scene renderer's surface material shader (SCN_BUMP: port/gs/scene/normal_map.h), for program 0x000 (world,
// rigid map objects, items) and program 0x280 (skinned entities, jointed props, gold, held arm/weapon).
// The vertex stage passes smooth per-vertex view-space position, normal, dominant light direction (game directional +
// point lights + smooth overhead fill), and baked shading luma (multiplied by q for perspective-correct interpolation
// with gl_Position.w == 1). The fragment stage builds a per-pixel tangent frame from view-space position and UV
// derivatives, optionally blends a smooth soft-saturated shading gradient toward brighter vertex lighting (bit 29),
// modulates diffuse by the perturbed normal, and adds gamma-correct GGX specular + grazing Fresnel tinted by the
// game's vertex lighting before fog.
// The draw's record: dest_offset.x is the material map's index in the texture table (R=Nx, G=Ny, B=roughness,
// A=specular); dest_offset.y packs strength in 256ths (bits 0..15), diagnostic view mode 0..5 (bits 26..28: 1 light
// source, 2 normals, 3 roughness, 4 specular reflectance, 5 specular light), and shading-derived light enable (bit 29).
#ifdef PCR_STAGE_VERTEX
layout(location = 6) noperspective out vec4 v_bump_pos;   // (xyz: view-space pos * q; w: q)
layout(location = 7) noperspective out vec4 v_bump_nrm;   // (xyz: view-space normal * q; w: baked shade luma * q)
layout(location = 8) noperspective out vec4 v_bump_light; // (xyz: view-space light dir * q; w: game light share * q)

float bump_luma(vec3 c) {
    return dot(c, vec3(0.299, 0.587, 0.114));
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
    float game = 0.0;
    for (int k = 0; k < 3; k++) {
        vec3 to = vec3(dirs[0][k], dirs[1][k], dirs[2][k]);
        float tlen2 = dot(to, to);
        if (tlen2 > 1e-12) {
            vec3 dir = to * inversesqrt(tlen2);
            float w = bump_luma(cols[k].rgb) * max(dot(n_m, dir), 0.0);
            if (w > 0.0) {
                light_m += dir * w;
                game += w;
            }
        }
    }
    int ps = mesh.q[slot * 4u + 4u].y != 0 ? 4 : 0;
    for (int l = 0; l < draws[record].info.x && l < 4; l++) {
        vec4 ppos = draws[record].point_pos[ps + l];
        vec3 to = ppos.xyz - pos_m;
        float p = dot(to, to);
        float w = bump_luma(draws[record].point_col[l].rgb) / 128.0 * max(1.0 - p * ppos.w, 0.0);
        if (w > 0.0 && p > 1e-6 && dot(n_m, to) > 0.0) {
            light_m += to * (w * inversesqrt(p));
            game += w;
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

    vec3 pos_v = mv3 * pos_m + mv_t;
    vec3 n_v = mv3 * n_m;
    float nv_len2 = dot(n_v, n_v);
    n_v = nv_len2 > 1e-12 ? n_v * inversesqrt(nv_len2) : vec3(0.0, 0.0, -1.0);

    vec3 l_v = mv3 * light_m;
    // Gentle view-space overhead fill when game lights are weak
    vec3 up_v = vec3(0.32, -0.88, 0.34);
    up_v -= n_v * dot(n_v, up_v);
    float up_len2 = dot(up_v, up_v);
    vec3 fallback_v = up_len2 > 1e-6 ? normalize(n_v * 1.15 + up_v * inversesqrt(up_len2) * 0.85) : n_v;
    float other = max(0.30 - game, 0.0);
    l_v += fallback_v * other;
    float share = game / max(game + other, 1e-6);

    if (moving) {
        int flags = draws[record].info.y;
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
}
#else
// Program 0x000 (world, rigid map objects, items) per-vertex view-space frame and smooth light direction.
void bump_vertex(uint at, uint record, uvec4 rgba, float q, bool moving) {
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
            float w = bump_luma(cols[k].rgb) * max(dot(n_m, dir), 0.0);
            if (w > 0.0) {
                light_m += dir * w;
                game += w;
            }
        }
    }
    for (int l = 0; l < draws[record].info.x && l < 4; l++) {
        vec4 ppos = draws[record].point_pos[l];
        vec3 to = ppos.xyz - pos_m;
        float p = dot(to, to);
        float w = bump_luma(draws[record].point_col[l].rgb) / 128.0 * max(1.0 - p * ppos.w, 0.0);
        if (w > 0.0 && p > 1e-6 && dot(n_m, to) > 0.0) {
            light_m += to * (w * inversesqrt(p));
            game += w;
        }
    }

    // Smooth overhead fill (game Y is down) in model space, biased toward n_m so it stays gently above the horizon
    mat3 model3 = mat3(draws[record].model);
    vec3 up_m = transpose(model3) * vec3(0.32, -0.88, 0.34);
    up_m -= n_m * dot(n_m, up_m);
    float up_len2 = dot(up_m, up_m);
    vec3 fallback_m = up_len2 > 1e-6 ? normalize(n_m * 1.15 + up_m * inversesqrt(up_len2) * 0.85) : n_m;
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
    if (moving) {
        // Apply the interpolated picture-between camera and object/model motion (vu1_000_maths.h's picture_move)
        int flags = draws[record].info.w;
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
}
#endif
#else
layout(location = 6) noperspective in vec4 v_bump_pos;
layout(location = 7) noperspective in vec4 v_bump_nrm;
layout(location = 8) noperspective in vec4 v_bump_light;

// c: modulated diffuse colour before fog; vc: vertex lighting colour (128 = 1.0x); uv/dx/dy in texels
uvec3 bumped(uvec3 c, uvec3 vc, vec2 uv, vec2 dx, vec2 dy) {
    float inv_q = 1.0 / max(abs(v_bump_pos.w), 1e-12);
    vec3 P = v_bump_pos.xyz * inv_q;
    vec3 N = v_bump_nrm.xyz * inv_q;
    float n_len2 = dot(N, N);
    N = n_len2 > 1e-12 ? N * inversesqrt(n_len2) : vec3(0.0, 0.0, -1.0);
    float shade = v_bump_nrm.w * inv_q;
    vec3 L = v_bump_light.xyz * inv_q;
    float l_len2 = dot(L, L);
    L = l_len2 > 1e-12 ? L * inversesqrt(l_len2) : N;
    float game_share = clamp(v_bump_light.w * inv_q, 0.0, 1.0);

    vec3 V = normalize(-P);
    vec3 dp1 = dFdx(P);
    vec3 dp2 = dFdy(P);

    // Optional smooth shading-gradient light (bit 29): soft-saturated tangent gradient toward brighter baked light
    // (no unit normalization near zero gradient, avoiding 180-degree flips across torch-lit crests)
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
    if (nl_base < 0.42) {
        vec3 lt = L - N * nl_base;
        float lt2 = dot(lt, lt);
        L = lt2 > 1e-12 ? normalize(N * 0.42 + lt * (sqrt(1.0 - 0.42 * 0.42) * inversesqrt(lt2))) : N;
    }

    int show = (pc.dest_offset.y >> 26) & 7;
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
    float strength = float(pc.dest_offset.y & 0xFFFF) / 256.0;
    vec3 n_ts = normalize(vec3(nxy * strength, nz));
    float roughness = t.b;
    float specular = t.a;

    if (show == 2) {
        return uvec3(clamp(n_ts * 0.5 + 0.5, 0.0, 1.0) * 255.0 + 0.5);
    }
    if (show == 3) {
        return uvec3(uint(clamp(roughness, 0.0, 1.0) * 255.0 + 0.5));
    }
    if (show == 4) {
        return uvec3(uint(clamp(specular, 0.0, 1.0) * 255.0 + 0.5));
    }

    // Per-pixel tangent basis (T along +U, B along +V) in view space: handles any handedness and mirrored UVs
    vec2 duv1 = dx / size;
    vec2 duv2 = dy / size;
    float det = duv1.x * duv2.y - duv2.x * duv1.y;
    vec3 Nw = N;
    if (abs(det) > 1e-12) {
        vec3 T = (dp1 * duv2.y - dp2 * duv1.y) / det;
        vec3 B = (dp2 * duv1.x - dp1 * duv2.x) / det;
        T -= N * dot(N, T);
        B -= N * dot(N, B);
        float t2 = dot(T, T), b2 = dot(B, B);
        if (t2 > 1e-12 && b2 > 1e-12) {
            T *= inversesqrt(t2);
            B *= inversesqrt(b2);
            Nw = normalize(T * n_ts.x + B * n_ts.y + N * n_ts.z);
        }
    }

    // 1. Diffuse normal modulation relative to flat smooth normal N
    float ndl_flat = max(dot(N, L), 0.38);
    float ndl_bump = max(dot(Nw, L), 0.0);
    float diff_ratio = clamp(ndl_bump / ndl_flat, 0.52, 1.42);
    vec3 diff_srgb = clamp(vec3(c) * diff_ratio / 255.0, 0.0, 1.0);

    // 2. GGX microfacet specular + Schlick Fresnel (dielectric F0 = 0.08 * specular; 0.5 -> 0.04)
    float ndv = max(dot(Nw, V), 0.02);
    float ndl = ndl_bump;
    vec3 H = normalize(L + V);
    float ndh = max(dot(Nw, H), 0.0);
    float vdh = max(dot(V, H), 0.0);

    float a = max(roughness * roughness, 0.04);
    float a2 = a * a;
    float denom = ndh * ndh * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159265 * denom * denom);
    float k = (roughness + 1.0);
    k = (k * k) * 0.125;
    float gv = ndv / (ndv * (1.0 - k) + k);
    float gl = ndl / (ndl * (1.0 - k) + k);
    float vis = (gv * gl) / max(4.0 * ndl * ndv, 0.001);

    float f0 = 0.08 * specular;
    float F = f0 + (1.0 - f0) * pow(1.0 - vdh, 5.0);
    float direct_spec = D * vis * F * ndl;

    // 3. Roughness-attenuated grazing Fresnel sheen (subtle rim on damp/worn stone and bevels)
    float smooth_fac = (1.0 - roughness) * (1.0 - roughness);
    float f_grazing = f0 + (max(1.0 - roughness, f0) - f0) * pow(1.0 - ndv, 4.0);
    float rim_spec = f_grazing * smooth_fac * specular * 0.35;

    // Tint specular by the game's vertex light (128 = 1.0x) in linear space so shadows stay dark and torches reflect warm
    vec3 lit_srgb = clamp(vec3(vc) / 128.0, 0.0, 1.6);
    vec3 lit_lin = lit_srgb * lit_srgb;
    vec3 spec_lin = lit_lin * (direct_spec * 2.4 + rim_spec);
    // Soft shoulder so bright torches don't clip specular highlights harshly
    spec_lin = spec_lin / (1.0 + spec_lin * 0.6);

    if (show == 5) {
        return min(uvec3(sqrt(clamp(spec_lin, 0.0, 1.0)) * 255.0 + 0.5), uvec3(255u));
    }

    vec3 out_srgb = sqrt(clamp(diff_srgb * diff_srgb + spec_lin, 0.0, 1.0));
    return min(uvec3(out_srgb * 255.0 + 0.5), uvec3(255u));
}
#endif
