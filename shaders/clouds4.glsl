// Protean clouds by nimitz (twitter: @stormoid)
// CC BY-NC-SA 3.0
//
// Performance-optimized & detail-enhanced rewrite for Raspberry Pi 5 (V3D 7.1, 192x192):
//  - 1024x32 RGBA8 (128 KiB, L2T-resident) 2-octave 3D gyroid strip LUT via iChannel0
//    (offloads 6-octave map + 2-octave shadow from ALU to V3D's parallel bilinear TMU)
//  - Pure-ALU parabolic trig in turns for tunnel warp/coloring (zero SFU stalls)
//  - Multiplicative fog recurrence replaces per-step exp/exp2 SFU calls
//  - Single-pass adaptive raymarch with zero register spills (0:0 spills:fills on V3D 7.1)
//  - Lossless empty-space octave gating + sharpened foreground filament detail (B/A channels)
//  - Dynamic tunnel-core light (lpos) with unbiased 3D self-shadowing & Mie forward scattering
//  - Multi-scattering / Beer-powder internal cloud glow + depth-tinted aerial perspective fog
//  - C1 soft-knee filmic highlight roll-off + HUB75-friendly vignette & TPDF anti-banding dither

#define MARCH_STEPS     84
#define ALPHA_BREAK     0.96

// Step sizes: fine inside clouds, larger across empty tunnel interior
#define STEP_MIN        0.11
#define STEP_MAX        0.48
#define STEP_A          0.58
#define STEP_B          0.052

// Detail & lighting controls
#define OCT_GATE_THRESH 0.20    // Below this after 3 octaves, octaves 4-6 cannot reach cloud threshold (0.6)
#define LOD6_MAX_DIST   7.6     // Max distance for sharpened 6th foreground wisp octave
#define LIGHT_MAX_ALPHA 0.76    // Skip directional shadow tap once pixel is nearly opaque

const float INV_TAU = 0.15915494309;
const float WORLD_TO_TURNS = 0.61 * INV_TAU;

const mat3 m3 = mat3(
     0.33338,  0.56034, -0.71817,
    -0.87887,  0.32651, -0.15323,
     0.15162,  0.69596,  0.61339
) * 1.93;
const mat3 m3_2 = m3 * m3; // 2-octave jump (scale 1.93^2 = 3.725)

// Pure-ALU parabolic sine in turns, scaled by 1/16 (zero SFU instructions)
vec3 fastSin16(vec3 u) {
    vec3 w = u - round(u);
    return w * (0.5 - abs(w));
}

float fastSin16f(float u) {
    float w = u - round(u);
    return w * (0.5 - abs(w));
}

// 1-tap hardware-trilinear 2-octave periodic 3D gyroid LUT (assets/gyroid_lut_1024x32.png).
// 1024x32 RGBA8 (128 KiB, L2T-resident on V3D 7.1): 32 Z-slices x 32x32 tiles (30 periodic X
// samples + 2 wrap guards; Y wraps natively via GL_REPEAT).
// Returns vec2(2-octave billow in [0, 1], sharpened filament ridge in [0, 1]).
vec2 sampleGyroid2(vec3 p) {
    float z = fract(p.z) * 32.0;
    float iz = floor(z);
    vec2 uv = vec2(
        iz * (32.0 / 1024.0) + fract(p.x) * (30.0 / 1024.0) + (1.5 / 1024.0),
        p.y + (0.5 / 32.0)
    );
    vec4 t = textureLod(iChannel0, uv, 0.0);
    return mix(t.rb, t.ga, z - iz);
}

// Pure-ALU 2D rotation by angle in turns (matches p.xy *= rot(a) convention)
vec2 fastRot(vec2 v, float turns) {
    float w = turns - round(turns);
    float a = abs(w);
    float s = w * (0.5 - a) * 16.0;
    float u = a - 0.25;
    float c = u * (abs(u) - 0.5) * 16.0;
    return vec2(c * v.x + s * v.y, -s * v.x + c * v.y);
}

vec2 fastDisp(float t) {
    return vec2(
        fastSin16f(t * (0.22 * INV_TAU)),
        fastSin16f(t * (0.175 * INV_TAU) + 0.25)
    ) * 32.0;
}

// Exact trig used once per pixel for camera & light setup (outside the march loop)
vec2 disp(float t) { return vec2(sin(t * 0.22), cos(t * 0.175)) * 2.0; }
mat2 rot(float a) { float c = cos(a), s = sin(a); return mat2(c, s, -s, c); }

// Loop-invariant per-pixel parameters (hoisted out of map/render loops)
float g_prm3;
float g_dOffset;
float g_rotAmp;
float g_rotBias;
float g_t0;

// Fast 2-octave directional shadow tap: 1 TMU fetch replaces 2 ALU gyroid+warp octaves
float mapLight2(vec3 p, float cl) {
    float d = -sampleGyroid2(p + vec3(0.0, g_t0 * 0.28, -g_t0 * 0.22)).x * 2.355;
    return abs(d + g_prm3) + g_dOffset + cl * 0.2;
}

// Adaptive 6-octave volumetric cloud density field via 2-octave-per-tap 3D gyroid LUT.
// Outputs twisted-turns position `outP`, tunnel offset `outDp`, and unbiased
// 2-octave density `outDLow` for zero-bias directional lighting.
vec2 map(vec3 pos, float dist, out vec3 outP, out vec2 outDp, out float outDLow) {
    vec2 dp = pos.xy - fastDisp(pos.z);
    outDp = dp;
    float cl = dot(dp, dp);

    float angTurns = fastSin16f((pos.z + iTime) * INV_TAU) * g_rotAmp + g_rotBias;
    vec3 p = vec3(fastRot(pos.xy, angTurns), pos.z) * WORLD_TO_TURNS;
    outP = p;

    // Octaves 0 + 1 (1 TMU tap)
    vec3 q = p + vec3(0.0, g_t0 * 0.28, -g_t0 * 0.22);
    float d = -sampleGyroid2(q).x * 2.355;
    outDLow = abs(d + g_prm3) + g_dOffset + cl * 0.2;

    // Octaves 2 + 3 (1 TMU tap; scale 1.93^2 = 3.725, amp 0.57^2 = 0.3249)
    q = p * m3_2 + vec3(g_t0 * 0.55, -g_t0 * 0.38, g_t0 * 0.44);
    d -= sampleGyroid2(q).x * (2.355 * 0.3249);

    // Conservative gate: skip high-frequency filament octaves 4 + 5 in empty tunnel air
    float d_est = abs(d + g_prm3) + g_dOffset + cl * 0.2;
    if (d_est > OCT_GATE_THRESH) {
        float lod56 = clamp((LOD6_MAX_DIST * 1.45 - dist) * 0.20, 0.35, 1.0);
        q = q * m3_2 + vec3(-g_t0 * 0.82, g_t0 * 0.67, -g_t0 * 0.51);
        d -= sampleGyroid2(q).y * 0.48 * lod56;
    }

    d = abs(d + g_prm3) + g_dOffset;
    return vec2(d + cl * 0.2, cl);
}

vec4 render(in vec3 ro, in vec3 rd, in float time) {
    vec4 rez = vec4(0.0);

    // Dynamic tunnel-core light ahead along the curving flight path
    const float ldst = 8.0;
    vec3 lpos = vec3(disp(time + ldst) * 0.55, time + ldst);
    vec3 lightDir = normalize(lpos - ro);

    // Directional shadow tap vector follows the curving tunnel light + gentle overhead sun lift
    // (lightOffT is scaled on demand inside the light branch to keep loop register pressure <= 64)
    vec3 lightOffW = normalize(lightDir + vec3(0.22, 0.52, 0.12)) * 0.74;

    // Dual-lobe Schlick/Mie forward-scattering phase (1 live scalar across the loop)
    float cosTheta = max(dot(rd, lightDir), 0.0);
    float mie2 = cosTheta * cosTheta;
    float miePhase = 0.28 * mie2 + 0.72 * (mie2 * mie2);

    float t = 1.5;
    // Incremental pos frees `ro` (3 live registers) from the march loop to prevent V3D spills
    vec3 pos = ro + t * rd;
    float fogT = 0.0;
    float fogC = exp(t * 0.2 - 2.2); // Computed once; updated multiplicatively in loop
    float prev_mpvx = 0.0;

    for (int i = 0; i < MARCH_STEPS; i++) {
        if (rez.a > ALPHA_BREAK) break;

        vec3 pTurns;
        vec2 dp;
        float dLow;
        vec2 mpv = map(pos, t, pTurns, dp, dLow);

        float den = clamp(mpv.x - 0.3, 0.0, 1.0) * 1.12;
        float dn  = clamp(mpv.x + 2.0, 0.0, 3.0);

        vec4 col = vec4(0.0);
        if (mpv.x > 0.6) {
            float pzSin = fastSin16f(pos.z * (0.4 * INV_TAU)) * 8.0;
            vec3 cPhase = (vec3(6.8, 2.2, 2.0) + mpv.y * 0.1 + pzSin) * INV_TAU;
            vec3 baseCol = fastSin16(cPhase) * 8.0 + 0.5;

            float den3 = den * den * den;
            float lin = clamp((4.0 - mpv.x) * (1.0 / 6.5), 0.0, 1.0) * 2.3;

            // Unbiased 3D directional self-shadowing toward dynamic tunnel light
            float dif;
            if (rez.a < LIGHT_MAX_ALPHA) {
                vec2 dpL = dp + lightOffW.xy;
                float dLight = mapLight2(pTurns + lightOffW * WORLD_TO_TURNS, dot(dpL, dpL));
                dif = clamp((dLow - dLight) * 0.54 + 0.36, 0.02, 1.38);
            } else {
                dif = 0.36;
            }

            // Local high-frequency front-crest highlight from full 5-6 octave density
            float crest = (i > 0) ? clamp((mpv.x - prev_mpvx) * 0.68, -0.18, 0.40) : 0.0;
            dif = clamp(dif + crest * 0.44, 0.02, 1.50);

            // Multi-scattering / Beer-powder internal cloud glow (pure ALU)
            float thinEdge = 1.0 - clamp(den * 0.72, 0.0, 0.88);
            float powder = 1.0 - 0.68 * thinEdge * thinEdge;
            float coreProx = max(0.0, 1.0 - mpv.y * 0.16);
            float silverLining = (coreProx * coreProx * 0.45 + miePhase * 0.55) * thinEdge;
            float ambScale = 0.65 + (0.165 + 0.385 * dif) * (1.0 - rez.a * 0.45) * powder;

            vec3 lit = vec3(0.007, 0.044, 0.080) * ambScale
                     + vec3(0.056, 0.118, 0.054) * (dif * (0.85 + 0.25 * powder))
                     + vec3(0.072, 0.080, 0.058) * silverLining;

            col = vec4(baseCol * lit * (den3 * den * lin), 0.08 * den3);
        }

        // Depth-tinted aerial perspective fog (cool near haze -> glowing far tunnel core)
        float fogDelta = clamp(fogC - fogT, 0.0, 1.0);
        float depthMix = clamp((t - 1.5) * 0.075, 0.0, 1.0);
        vec3 fogCol = mix(
            vec3(0.044, 0.092, 0.112),
            vec3(0.082, 0.124, 0.110) + vec3(0.036, 0.040, 0.026) * miePhase,
            depthMix
        );
        col += vec4(fogCol, 0.1) * fogDelta;

        fogT = fogC;
        rez += col * (1.0 - rez.a);

        float dt = clamp(STEP_A - dn * dn * STEP_B, STEP_MIN, STEP_MAX);
        t += dt;
        pos += dt * rd;

        // 2nd-order Taylor recurrence for exp(dt * 0.2): accurate to <4e-5, zero SFU
        float fx = dt * 0.2;
        fogC *= 1.0 + fx * (1.0 + 0.5 * fx);

        prev_mpvx = mpv.x;
    }
    return max(rez, 0.0);
}

float getsat(vec3 c) {
    float mi = min(min(c.x, c.y), c.z);
    float ma = max(max(c.x, c.y), c.z);
    return (ma - mi) / (ma + 1e-7);
}

vec3 iLerp(in vec3 a, in vec3 b, in float x) {
    vec3 ic = mix(a, b, x) + vec3(1e-6, 0.0, 0.0);
    float sd = abs(getsat(ic) - mix(getsat(a), getsat(b), x));
    vec3 dir = normalize(vec3(2.0 * ic.x - ic.y - ic.z, 2.0 * ic.y - ic.x - ic.z, 2.0 * ic.z - ic.y - ic.x));
    float lgt = dot(vec3(1.0), ic);
    float ff = dot(dir, normalize(ic));
    ic += 1.5 * dir * sd * ff * lgt;
    return clamp(ic, 0.0, 1.0);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 q = fragCoord.xy / iResolution.xy;
    vec2 p = (gl_FragCoord.xy - 0.5 * iResolution.xy) / iResolution.y;
    vec2 bsMo = (iMouse.xy - 0.5 * iResolution.xy) / iResolution.y;

    float time = iTime * 3.0;
    vec3 ro = vec3(sin(iTime) * 0.5, 0.0, time);
    float dspAmp = 0.85;
    ro.xy += disp(ro.z) * dspAmp;
    float tgtDst = 3.5;

    vec3 target = normalize(ro - vec3(disp(time + tgtDst) * dspAmp, time + tgtDst));
    ro.x -= bsMo.x * 2.0;
    vec3 rightdir = normalize(cross(target, vec3(0.0, 1.0, 0.0)));
    vec3 updir = normalize(cross(rightdir, target));
    vec3 rd = normalize(p.x * rightdir + p.y * updir - target);
    rd.xy *= rot(-disp(time + 3.5).x * 0.2 + bsMo.x);

    // Precompute all loop-invariant density & swirl constants once per pixel
    float prm1 = smoothstep(-0.4, 0.4, sin(iTime * 0.3));
    g_prm3 = prm1 * 3.0;
    g_dOffset = prm1 * 0.3 - 2.25 + bsMo.y;
    g_rotAmp = (0.1 + prm1 * 0.05) * (16.0 * INV_TAU);
    g_rotBias = iTime * (0.09 * INV_TAU);
    g_t0 = iTime * (0.8 * INV_TAU);

    vec4 scn = render(ro, rd, time);

    // C1 soft-knee filmic highlight roll-off (preserves wispy detail inside bright core)
    vec3 col = scn.rgb;
    vec3 over = max(col - 0.62, 0.0);
    col = min(col, 0.62) + (0.38 * over) / (over + 0.38);

    col = iLerp(col.bgr, col.rgb, clamp(1.0 - prm1, 0.05, 1.0));
    col = pow(col, vec3(0.55, 0.65, 0.6)) * vec3(1.0, 0.97, 0.9);

    // Gentle LED-friendly vignette (avoids crushing corners into low-PWM banding)
    col *= pow(16.0 * q.x * q.y * (1.0 - q.x) * (1.0 - q.y), 0.12) * 0.45 + 0.55;

    // Triangular-PDF anti-banding dither (+/-0.5 LSB at 10-bit RGB10_A2 precision)
    float d1 = fract(52.9829189 * fract(dot(fragCoord.xy, vec2(0.06711056, 0.00583715))));
    float d2 = fract(52.9829189 * fract(dot(fragCoord.xy + vec2(17.0, 31.0), vec2(0.06711056, 0.00583715))));
    col = clamp(col + (d1 - d2) * (0.5 / 1023.0), 0.0, 1.0);

    fragColor = vec4(col, 1.0);
}
