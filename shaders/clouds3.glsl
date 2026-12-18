/*
    Optimized variant of shaders/clouds3.glsl for Raspberry Pi 5 (V3D 7.1)
    Original golfed credits: -7 chars by @iapafoto, -2 chars by @bug + fix for div by zero
*/

// Refined parabolic sine approximation (scaled by 1/57.6), input in turns (u = x / 2pi).
// Max error ~0.001 vs sin(2pi*u) while avoiding V3D SFU sin instructions.
vec3 fastSin57(vec3 u) {
    vec3 w = u - round(u);
    vec3 z = w * (0.5 - abs(w));
    return z * (0.21527778 + abs(z));
}

void mainImage(out vec4 o, vec2 u) {
    float t = iTime;
    const float INV_TAU = 0.15915494309;
    const float K30 = 30.0 * INV_TAU;
    const float STEP = 57.6 * 0.3 * INV_TAU;
    const float HSTEP = 0.5 * STEP;

    // Wrap phase by exact periods (1 turn for t02, 128 turns for t30) so
    // mediump/fp32 precision stays sharp across long runtimes.
    float t02 = fract((0.2 * INV_TAU) * t);
    float ht02 = 0.5 * t02;
    float t30 = mod(K30 * t, 128.0) + t02;

    u = (u - 0.5 * iResolution.xy) / iResolution.y;

    float d = 0.0;
    // Hoist loop-invariant sun/sky glow term out of the 100-step raymarch loop
    float acc = 100.0 / length(u + u - 0.8);
    vec2 u30 = K30 * u;
    float c0 = 1.40625 * INV_TAU - t02;

    int i = 0;
    for (; i < 100; i++) {
        // Exit once the ray permanently leaves the cloud band [-12, +4]
        if (abs(u.y * d + 4.0) > 8.0) break;

        // Evaluate all 8 octaves in normalized turn-frequency space (halving each octave)
        vec3 a = vec3(u30.x * d + t02, u30.y * d + t02, K30 * d + t30);
        vec3 v;
        float sh;

        v = fastSin57(a); sh = ht02 - HSTEP * abs(v.x + v.y + v.z); a.x = 0.5 * a.x + ht02; a.yz = 0.5 * a.yz + sh;
        v = fastSin57(a); sh = ht02 - HSTEP * abs(v.x + v.y + v.z); a.x = 0.5 * a.x + ht02; a.yz = 0.5 * a.yz + sh;
        v = fastSin57(a); sh = ht02 - HSTEP * abs(v.x + v.y + v.z); a.x = 0.5 * a.x + ht02; a.yz = 0.5 * a.yz + sh;
        v = fastSin57(a); sh = ht02 - HSTEP * abs(v.x + v.y + v.z); a.x = 0.5 * a.x + ht02; a.yz = 0.5 * a.yz + sh;
        v = fastSin57(a); sh = ht02 - HSTEP * abs(v.x + v.y + v.z); a.x = 0.5 * a.x + ht02; a.yz = 0.5 * a.yz + sh;
        v = fastSin57(a); sh = ht02 - HSTEP * abs(v.x + v.y + v.z); a.x = 0.5 * a.x + ht02; a.yz = 0.5 * a.yz + sh;
        v = fastSin57(a); sh = ht02 - HSTEP * abs(v.x + v.y + v.z); a.x = 0.5 * a.x + ht02; a.yz = 0.5 * a.yz + sh;
        v = fastSin57(a); a.y -= STEP * abs(v.x + v.y + v.z);

        float s = 0.05 + (0.85333333 * 6.2831853) * abs(c0 + a.y);
        d += s;
        acc += 1.0 / s;
    }

    // Closed-form geometric series for remaining steps outside the cloud band
    if (i < 100) {
        float s0 = 0.05 + 0.2 * abs(3.44 + u.y * d);
        float r = max(0.2 * abs(u.y), 1e-4);
        float n = float(100 - i);
        acc += ((1.0 + r) / (s0 * r)) * (1.0 - exp2(-n * log2(1.0 + r)));
    }

    // Grayscale output: compute tanh once instead of 4x across vec4
    o = vec4(tanh(acc * 1e-3));
}
