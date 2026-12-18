// Retro CRT TV post-processing shader tuned for a 192x192 HUB75 LED matrix.
// Samples live video frames from iChannel0 (Shadertoy-compatible GLES 3.10 mediump).
//
// Usage:
//   ./build/release/example_runtime --width 192 --height 192 --file video.mp4 --video-shader shaders/retro_tv.glsl
//   python3 -m hub75gpu --width 192 --height 192 --video video.mp4 --video-shader shaders/retro_tv.glsl

#define CRT_CURVATURE     0.14   // Glass tube barrel distortion (0.0 = flat)
#define CRT_ZOOM          1.012  // Keeps mid-edges within ~1-2 LEDs of the panel border
#define CRT_CORNER_RADIUS 0.075  // Rounded CRT corner radius in normalized half-space
#define SCANLINE_COUNT    64.0   // 192 / 64 = 3 LED rows per scanline (moiré-free)
#define SCANLINE_STRENGTH 0.32   // Scanline trough depth (0.0..0.6)
#define CHROMA_SHIFT      0.0045 // Horizontal RGB convergence offset
#define PHOSPHOR_BLOOM    0.20   // Soft 4-tap phosphor halation
#define SCAN_BAR_SPEED    0.35   // Vertical electron-beam sweep rate (sweeps/sec, top->bottom)
#define SCAN_BAR_STRENGTH 0.24   // Leading phosphor excitation boost on the vertical scan band
#define SCAN_BAR_DARKEN   0.16   // Pre-refresh phosphor decay darkening just ahead of the beam
#define SCAN_BAR_DECAY    8.5    // Exponential phosphor persistence decay behind the beam
#define STATIC_STRENGTH   0.025  // Subtle analog monitor grain
#define EDGE_DARKEN       0.26   // Subtle darkening right near all four screen edges
#define CORNER_DARKEN     0.58   // Deeper CRT tube shadow in the four corners
#define VIGNETTE_STRENGTH 0.16   // Gentle overall radial tube falloff
#define TUBE_GLASS_FLOOR  0.016  // Faint ambient glow on dark CRT glass

// mediump/fp16-safe 2D hash (no large sin multipliers)
float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 19.19);
    return fract((p3.x + p3.y) * p3.z);
}

// Barrel distortion mapping screen coords [-1, 1] onto a curved CRT glass tube.
// Normalized by (1 + CRT_CURVATURE) so mid-edges stay right at the display border
// while the corners bow smoothly inward like a real glass CRT.
vec2 crtCurve(vec2 p) {
    float r2 = dot(p, p);
    float norm = 1.0 / (1.0 + CRT_CURVATURE);
    return p * ((1.0 + CRT_CURVATURE * r2) * norm * CRT_ZOOM);
}

// Signed distance to rounded CRT glass aperture in [-1, 1] space
float crtApertureSDF(vec2 p, vec2 halfSize, float radius) {
    vec2 q = abs(p) - (halfSize - vec2(radius));
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;
}

vec3 sampleVideo(vec2 uv) {
    return texture(iChannel0, clamp(uv, vec2(0.0), vec2(1.0))).rgb;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float t = mod(iTime, 600.0);
    vec2 res = max(iResolution.xy, vec2(1.0));
    vec2 screenUV = fragCoord / res;
    vec2 centered = screenUV * 2.0 - 1.0;

    // Curved CRT coordinates in [-1, 1] and normalized [0, 1]
    vec2 curved = crtCurve(centered);
    vec2 uv = curved * 0.5 + 0.5;

    // Anti-aliased rounded CRT screen aperture & subtle dark bezel rim
    float dist = crtApertureSDF(curved, vec2(0.995), CRT_CORNER_RADIUS);
    float pixelWidth = 2.0 / min(res.x, res.y);
    float mask = 1.0 - smoothstep(-pixelWidth, pixelWidth, dist);

    // Subtle dark plastic/glass bezel highlight right outside the screen edge
    float bezel = smoothstep(0.045, 0.008, dist) * (1.0 - mask);
    vec3 bezelColor = vec3(0.032, 0.030, 0.028) * bezel;
    bezelColor *= 0.75 + 0.25 * (1.0 - screenUV.y + (1.0 - screenUV.x) * 0.5);

    if (mask <= 0.001) {
        fragColor = vec4(bezelColor, 1.0);
        return;
    }

    // Steady CRT geometry (no horizontal wobble)
    vec2 sampleUV = uv;

    // Subtle RGB electron-gun convergence drift (stronger toward left/right edges)
    float edgeFactor = 0.55 + 0.75 * abs(curved.x);
    float shift = CHROMA_SHIFT * edgeFactor;
    float r = sampleVideo(sampleUV + vec2( shift,  0.0008 * curved.y)).r;
    float g = sampleVideo(sampleUV).g;
    float b = sampleVideo(sampleUV + vec2(-shift, -0.0008 * curved.y)).b;
    vec3 col = vec3(r, g, b);

    // Soft 4-tap phosphor bloom / halation for bright highlights
    vec2 bloomStep = 1.5 / res;
    vec3 blur = 0.25 * (
        sampleVideo(sampleUV + vec2( bloomStep.x, 0.0)) +
        sampleVideo(sampleUV + vec2(-bloomStep.x, 0.0)) +
        sampleVideo(sampleUV + vec2(0.0,  bloomStep.y)) +
        sampleVideo(sampleUV + vec2(0.0, -bloomStep.y))
    );
    vec3 brightGlow = max(blur - vec3(0.45), vec3(0.0)) * 1.8;
    col += brightGlow * PHOSPHOR_BLOOM;

    // Slight NTSC warm phosphor grade and contrast punch for LED matrix readability
    col = mix(col, col * vec3(1.05, 1.01, 0.94), 0.65);
    col = pow(max(col, vec3(0.0)), vec3(0.95));

    // Horizontal CRT scanlines aligned cleanly to 192px height (64 lines = 3px pitch)
    float scanWave = 0.5 + 0.5 * cos(uv.y * SCANLINE_COUNT * 6.2831853);
    // Bright pixels bloom vertically into scanline gaps like a real CRT beam
    float luma = dot(col, vec3(0.299, 0.587, 0.114));
    float scanDepth = SCANLINE_STRENGTH * (1.0 - 0.35 * luma);
    float scanline = (1.0 - scanDepth) + scanDepth * scanWave;
    col *= scanline;

    // Very subtle vertical phosphor texture (gentle enough not to clash with LED pitch)
    float slotWave = 0.96 + 0.04 * cos(fragCoord.x * 3.14159265);
    col *= slotWave;

    // Vertical CRT electron-beam scan & tracking band (sweeps top -> bottom)
    // Primary beam: sharp phosphor excitation crest with exponential persistence tail above it,
    // and subtle pre-refresh phosphor dimming just ahead of (below) the beam.
    float beamY = fract(1.0 - t * SCAN_BAR_SPEED);
    float behind = fract(uv.y - beamY);
    float beamCrest = exp(-behind * SCAN_BAR_DECAY) * smoothstep(0.0, 0.022, behind);
    float preDim = smoothstep(0.82, 0.995, behind) * (1.0 - smoothstep(0.995, 1.0, behind));

    // Secondary fainter harmonic refresh band (half-frame offset) for CRT beat-scan look
    float behind2 = fract(behind + 0.5);
    float beamCrest2 = exp(-behind2 * (SCAN_BAR_DECAY * 1.35)) * smoothstep(0.0, 0.025, behind2);

    float scanGain = 1.0 + beamCrest * SCAN_BAR_STRENGTH
                         + beamCrest2 * (SCAN_BAR_STRENGTH * 0.35)
                         - preDim * SCAN_BAR_DARKEN;
    col *= scanGain;
    // Slight cool phosphor excitation flash right at the active beam crest
    col += vec3(0.035, 0.042, 0.050) * beamCrest * (0.35 + 0.65 * luma);

    // Subtle analog monitor grain
    float grain = hash12(floor(fragCoord) + vec2(floor(t * 30.0) * 1.37, floor(t * 17.0) * 0.73));
    col += (grain - 0.5) * STATIC_STRENGTH;

    // CRT glass ambient floor + soft top-left curved glass reflection
    vec2 glossPos = curved - vec2(-0.42, 0.48);
    float gloss = exp(-dot(glossPos * vec2(1.4, 2.2), glossPos * vec2(1.4, 2.2)) * 2.4) * 0.045;
    col = max(col, vec3(0.0)) + vec3(TUBE_GLASS_FLOOR * 0.85, TUBE_GLASS_FLOOR, TUBE_GLASS_FLOOR * 1.1) + vec3(gloss);

    // Gentle edge falloff, deeper corner shadow, and light radial vignette
    float r2 = dot(curved, curved);
    float vignette = clamp(1.0 - r2 * VIGNETTE_STRENGTH * 0.5, 0.55, 1.0);
    float edgeFade = smoothstep(0.0, 0.16, -dist);
    float edgeDarken = mix(1.0 - EDGE_DARKEN, 1.0, edgeFade);
    vec2 c2 = clamp(curved * curved, vec2(0.0), vec2(1.0));
    float cornerFactor = pow(c2.x * c2.y, 0.8);
    float cornerDarken = 1.0 - CORNER_DARKEN * cornerFactor;
    col *= vignette * edgeDarken * cornerDarken;

    // Composite curved tube inside bezel
    vec3 finalColor = mix(bezelColor, clamp(col, 0.0, 1.0), mask);
    fragColor = vec4(finalColor, 1.0);
}
