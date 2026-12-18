/*
    https://www.shadertoy.com/view/7XlGDs
    glow set to 11
    
    Playing around with recently learned stuff:
        reflections - just reflect and march with 'p+n*.015' as the new 'ro'
                      you can do it in one march, i'm doing two because it's easier
                      on my brain :D
                      
        cam modes - ty @dathor - set up different ro per scene, rot, translate, etc
        
        hexagons -  adapted @Shane's code from "Hexagonal Blocks"
                    no real functional changes (ty :D)
                    https://www.shadertoy.com/view/XdjyWD
                    
        the glow could be tweaked but it's like whack-a-mole sometimes, idk :/
*/

#define T (sin(iTime*.7)*16.+iTime*5e1)
#define P(z) (vec3(cos((z)*.013)*22.+cos((z)*.03)*16., \
                   cos((z)*.011)*12., (z)))
#define R(a) mat2(cos(a+vec4(0,33,11,0)))
#define N normalize
#define HEXSCALE 12.
#define HEXDEPTH 8.
#define INV_HEXSCALE (1. / 12.)
#define HEX_HD_SCALE (8. / 12.)

// Dave Hoskins, "Hash without Sine" https://www.shadertoy.com/view/4djSRW
float hash12(vec2 p)
{
    vec3 p3  = fract(vec3(p.xyx) * .1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

// *Hex functions adapted from
// Shane, "Hexagonal Blocks" https://www.shadertoy.com/view/XdjyWD
float sdHex(vec3 q, vec3 b) {
    q = abs(q);
    return max(q.x - b.x, max(q.y*.866025 + q.z*.5 - b.y, q.z - b.z));
}

float sdHexPylon(vec2 uv, float side, vec2 offs, float pIn, float time) {
    const vec2 c = vec2(.866025, 1.);
    const vec2 invC = vec2(1.1547005, 1.);
    vec2 id = floor((uv - offs) * invC) + offs;
    float h = hash12(id + side);
    h = (1. + .6 * sin(h * 6.283 + time * (h + .5) * 2.)) * .6;
    float hd = h * HEX_HD_SCALE;
    return sdHex(vec3(pIn - hd*.5, uv - (id + .5) * c), vec3(hd*.5, .2, .2));
}

float sdTunnelHexes(vec3 p, float pIn, float t) {
    vec2 uv = p.zy * .5;
    float side = sign(p.x) * 17.;
    float d = sdHexPylon(uv, side, vec2(0., 0.), pIn, t);
    d = min(d, sdHexPylon(uv, side, vec2(0., .5), pIn, t));
    d = min(d, sdHexPylon(uv, side, vec2(.5, .25), pIn, t));
    d = min(d, sdHexPylon(uv, side, vec2(.5, .75), pIn, t));
    return d;
}

bool shouldReflect;
vec3 lights;

float mapCore(vec3 p, bool accumLights) {
    vec3 q = P(p.z);
    p.xy -= q.xy;

    float rad = 6. + sin(p.z*.02);
    vec2 h = vec2(cos(p.z * .2), sin(p.z * .1)) * rad;

    float squiggle = .2 + .8 * (length(p.xy - h - vec2(0., 1e1)) - .8);

    if (accumLights) {
        lights += 1e1 * (1. + cos(p.z*.01 + vec3(6, 4, 2))) / (.05 + abs(squiggle));
    }

    vec3 ap = abs(p);
    float wall = 32. - ap.x;
    float floorCeil = 22. - ap.y;

    float tex = 0.;
    if (floorCeil - 1. < min(wall, squiggle)) {
        tex = length(sin(p * cos(p.yzx * (1. / 30.)) * 4.) / (p * 4.));
    }
    float tun = min(wall, floorCeil - tex);
    float tunClamped = max(1. - ap.x, tun);
    float best = min(squiggle, tunClamped);

    // Hex pylons protrude at most 0.96 * HEXDEPTH (7.68) from the wall;
    // skip all 4 pylon evaluations whenever the ray is further inside the tunnel.
    float hx = wall - 7.7;
    if (hx < best) {
        hx = sdTunnelHexes(p * INV_HEXSCALE, wall * INV_HEXSCALE, iTime) * HEXSCALE;
    }

    if (accumLights) {
        shouldReflect = !(squiggle < hx && squiggle < tun);
    }
    return min(hx, best);
}

float map(vec3 p) {
    return mapCore(p, true);
}

float mapDist(vec3 p) {
    return mapCore(p, false);
}

void getCam(float f, float t, out vec3 ro, inout vec3 rd) {

    // Cam A
    if (f < 20.) {
        ro = P(t) + vec3(sin(t*.03)*6., -.2, 0);
        rd.xz *= R(t*.01);
    // Cam B
    } else if (f < 40.) {
        ro = P(-t) + vec3(sin(t*.03)*6., -.2, 0);
        rd.yz *= R(.18);

    // Cam C
    } else {
        ro = P(-t) + vec3(sin(t*.01)*12., -5., 0);
        rd.yz *= R(.32);
        rd.xy *= R(t*.01);
        rd.xz *= R(sin(t*.005)*.5);
    }
    rd = normalize(rd);
}

void mainImage(out vec4 o, in vec2 u) {
    float i = 0., s = 0., d = 0.;
    float t = T;
    float f = mod(iTime, 60.), fi = mod(iTime, 20.),
          fade = smoothstep(0., 1., fi) * smoothstep(20., 19., fi);

    vec3 r = iResolution;
    u = (u - r.xy * .5) / r.y;
    u.y -= .15;
    vec3 col = vec3(0);
    lights = vec3(0);

    vec3 p = P(t), ro = p,
         Z = N(P(t + 8.) - p),
         X = N(vec3(Z.z, 0, -Z)),
         D = N(vec3(R(sin(t*.01)*.4)*u, 1.3)
            * mat3(-X, cross(X, Z), Z));

    getCam(f, t, ro, D);
    for (; i++ < 64.;) {
        p = ro + D * d * .92;
        d += s = map(p);
        col += 4. * lights + 1. / max(s, .01);
        if (d > 250.) break;
    }

    // normal, tetrahedron https://iquilezles.org/articles/normalsSDF/
    const float h = .005;
    const vec2 k = vec2(1, -1);
    vec3 n = N(k.xyy * mapDist(p + k.xyy * h) +
               k.yyx * mapDist(p + k.yyx * h) +
               k.yxy * mapDist(p + k.yxy * h) +
               k.xxx * mapDist(p + k.xxx * h));

    col *= (.1 + max(dot(n, -D), 0.));

    if (shouldReflect) {
        vec3 ref = vec3(0);
        lights = vec3(0);
        for (p += n * .015, D = reflect(D, n), s = 0., i = 0.; i++ < 16.;) {
            p += D * s * .92;
            s = map(p);
            ref += 4. * lights + 1. / max(s, .01);
            if (s < .05) break;
        }

        col += col * ref / 1.3e2;
    }

    o = vec4(tanh(col * (exp(-d * .0025) / 5.2e4)) * fade, 1.);
}

