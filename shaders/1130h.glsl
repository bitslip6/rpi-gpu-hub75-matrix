// Consolidated single-pass version of Shadertoy Buffer A + Image radial bokeh blur.
// Buffer A is evaluated per tap; Image pass performs a peripheral lens blur whose radius
// grows smoothly from 0 in the center (r <= 0.4) to 0.025 * iResolution.y near the edges.
//
// Tuning: BLUR_SAMPLES controls outer-edge bokeh taps (center always uses 1 tap).
//   1  = sharpest / fastest (no edge blur)
//   2  = fast zero-mean symmetric 2-tap edge blur
//   4  = balanced (zero-mean rotated 4-tap disk quadrature)
//   8+ = smoother Vogel disk spiral (original Shadertoy Image pass used 48 via Buffer A)
#define BLUR_SAMPLES 1

#define N(a) mat2(cos(a + vec4(0., 33., 11., 0.)))

float fastAtan2(float y, float x) {
    float ax = abs(x), ay = abs(y);
    float mn = min(ax, ay), mx = max(ax, ay);
    float a = mn / max(mx, 1e-6);
    float a2 = a * a;
    float r = ((-0.0464964749 * a2 + 0.15931422) * a2 - 0.327622764) * a2 * a + a;
    if (ay > ax) r = 1.57079637 - r;
    if (x < 0.) r = 3.14159274 - r;
    return y < 0. ? -r : r;
}

vec3 renderBufferA(vec2 C, float t, vec3 res, mat2 rotXY, mat3 camRot, vec2 camOff) {
    float g = 0., e = 0., R = 0., invR = 0., s = 0., plen = 0.;
    vec3 o = vec3(0.), p, v;
    vec3 d = camRot * normalize(vec3(C - .5 * res.xy, res.y));
    float t5 = t * .5, t3 = t * .3, t2 = t * .2;

    for (int i = 0; i < 60; i++) {
        p = d * g;
        p.z += t;
        p.xy += camOff - vec2(sin(p.z * .3), cos(p.z * .2));
        plen = max(length(p.xy), 1e-5);
        e = 2.5 - plen;

        // Empty-space skip while marching through the open tunnel core
        if (e > .5) {
            g += e * .8 + .004;
            continue;
        }

        v = vec3(
            p.xy * rotXY
                + .35 * vec2(sin(p.z * .5 + t3), cos(p.z * .4 + t2)),
            p.z * .5);
        s += 1.; v += sin(v.yzx * (s * .6) + t5) * (.6 / s);
        s += 1.; v += sin(v.yzx * (s * .6) + t5) * (.6 / s);
        s += 1.; v += sin(v.yzx * (s * .6) + t5) * (.6 / s);
        s += 1.; v += sin(v.yzx * (s * .6) + t5) * (.6 / s);

        R = max(length(v.xy), 1e-5);
        invR = 1. / R;
        s = fastAtan2(v.x, v.y) - t;
        v = vec3(log(R) + s * .3183 - t, sin(5. * s) * .5, v.y * invR + p.z * .3) + .5;

        v -= round(v); R *= s = dot(v, v) + .25; v /= s;
        v -= round(v); R *= s = dot(v, v) + .25; v /= s;
        v -= round(v); R *= s = dot(v, v) + .25; v /= s;
        v -= round(v); R *= s = dot(v, v) + .25; v /= s;
        v -= round(v); R *= s = dot(v, v) + .25; v /= s;
        v -= round(v); R *= s = dot(v, v) + .25; v /= s;
        v -= round(v); R *= s = dot(v, v) + .25; v /= s;
        v -= round(v); R *= s = dot(v, v) + .25; v /= s;
        v -= round(v); R *= s = dot(v, v) + .25;
        e = max(e, -R * 8.);

        g += e = abs(e) * .8 + .004;
        v = .5 * exp(-sin(vec3(4., 5., 1.) + 4. * invR));
        s = 1. - abs(dot(p.xy, d.xy)) / plen;
        s *= s * s * exp(-g * .3);
        v = mix(v, vec3(.6, .85, 1.), s * .8);
        o += 1.333333 * ((exp(-e * 9.) * (1. + s) / 70. + exp(-R * 3e2) / 40.) * v
             + exp(-e * 6e2) * vec3(1. / 300., 1. / 600., 1. / 1200.));
    }

    // Match original loop-exit evaluation of e before final darkening
    p = d * g;
    p.z += t;
    p.xy += camOff - vec2(sin(p.z * .3), cos(p.z * .2));
    e = 2.5 - length(p.xy);
    return max(o - log(1. + abs(e)) * .3, 0.);
}

void mainImage(out vec4 o, vec2 C) {
    float t = iTime;
    mat2 rotXY = N(sin(t));
    mat2 rotYZ = N(cos(t * .4) * .15);
    mat2 rotXZ = N(-sin(t * .3) * .2);
    // Equivalent to: d.xy *= rotXY; d.yz *= rotYZ; d.xz *= rotXZ;
    mat3 mXY = mat3(
        rotXY[0][0], rotXY[1][0], 0.,
        rotXY[0][1], rotXY[1][1], 0.,
        0.,          0.,          1.
    );
    mat3 mYZ = mat3(
        1., 0.,          0.,
        0., rotYZ[0][0], rotYZ[1][0],
        0., rotYZ[0][1], rotYZ[1][1]
    );
    mat3 mXZ = mat3(
        rotXZ[0][0], 0., rotXZ[1][0],
        0.,          1., 0.,
        rotXZ[0][1], 0., rotXZ[1][1]
    );
    mat3 camRot = mXZ * mYZ * mXY;
    vec2 camOff = vec2(cos(t * .5) + sin(t * .3), sin(t * .5) + cos(t * .2));

    vec2 r = iResolution.xy, u = C / r;
    float k = smoothstep(.4, 1.25, length(u + u - 1.)) * .025 * r.y;

#if BLUR_SAMPLES <= 1
    o = vec4(renderBufferA(C, t, iResolution, rotXY, camRot, camOff), 1.);
#else
    if (k < .2) {
        o = vec4(renderBufferA(C, t, iResolution, rotXY, camRot, camOff), 1.);
        return;
    }

    vec3 col = vec3(0.);
#if BLUR_SAMPLES == 2
    // Zero-mean symmetric 2-tap blur
    vec2 dirs[2] = vec2[2](vec2(.653, .271), vec2(-.653, -.271));
    for (int i = 0; i < 2; i++) {
        col += renderBufferA(C + dirs[i] * k, t, iResolution, rotXY, camRot, camOff);
    }
    o = vec4(col * .5, 1.);
#elif BLUR_SAMPLES == 4
    // Zero-mean, variance-matched (RMS radius = k / sqrt(2)) rotated 4-tap disk
    vec2 dirs[4] = vec2[4](
        vec2( .653,  .271),
        vec2(-.271,  .653),
        vec2(-.653, -.271),
        vec2( .271, -.653)
    );
    for (int i = 0; i < 4; i++) {
        col += renderBufferA(C + dirs[i] * k, t, iResolution, rotXY, camRot, camOff);
    }
    o = vec4(col * .25, 1.);
#else
    const float N_SAMPLES = float(BLUR_SAMPLES);
    for (int i = 0; i < BLUR_SAMPLES; i++) {
        float fi = float(i);
        vec2 off = k * sqrt((fi + .5) / N_SAMPLES) * cos(fi * 2.4 + vec2(0., 11.));
        col += renderBufferA(C + off, t, iResolution, rotXY, camRot, camOff);
    }
    o = vec4(col / N_SAMPLES, 1.);
#endif
#endif
}
