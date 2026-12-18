// CC0: Just another cube
// Original: https://twigl.app?ol=true&ss=-OW-y9xgRgWubwKcn0Nd
// Explicit declarations and bounded math for OpenGL ES mediump on Raspberry Pi.
// The runtime supplies precision, uniforms, and the mainImage entry-point wrapper.

const float EPSILON = 0.001;
const int MAX_STEPS = 128;
mat2 rotation = mat2(1.0);

// Rounded cube with fine surface detail. Scaling before taking the eighth
// power avoids both overflow far away and underflow near the cube's surface.
float sceneDistance(vec3 p) {
    p.xy *= rotation;
    p.xz *= rotation;
    vec3 pattern = sin(123.0 * p);
    vec3 a = abs(p);
    float scale = max(max(a.x, a.y), max(a.z, EPSILON));
    vec3 q = a / scale;
    q *= q;
    q *= q;
    float cube = scale * pow(dot(q, q), 0.125) - 0.5;

    // Multiply by 1e-5 instead of dividing by 1e5 (outside mediump range).
    float detail = 1.0 + pattern.x * pattern.y * pattern.z;
    detail *= detail;
    detail *= detail;
    detail *= detail;
    return cube - detail * 0.00001;
}

void mainImage(out vec4 color, in vec2 fragCoord) {
    rotation = mat2(cos(0.3 * iTime + vec4(0.0, 11.0, 33.0, 0.0)));
    vec3 ray = normalize(vec3(fragCoord - 0.5 * iResolution.xy, iResolution.y));
    vec3 base = vec3(1.0, 2.0, 9.0) * EPSILON;
    vec3 p = vec3(0.0, 0.0, -2.0);
    vec3 shaded = vec3(0.0);
    float travel = 0.0;
    float glow = 9.0;
    bool hit = false;

    for (int step = 0; step < MAX_STEPS; ++step) {
        p = vec3(0.0, 0.0, -2.0) + travel * ray;
        float distanceToCube = sceneDistance(p);
        float shell = abs(length(p) - 0.6);
        glow = min(glow, max(shell, distanceToCube));
        if (distanceToCube <= EPSILON) {
            hit = true;
            break;
        }
        travel += distanceToCube;
        if (travel >= 9.0) {
            break;
        }
    }

    if (hit) {
        // Evaluate each sample separately: no assignments or side effects
        // hidden in expressions, and no uninitialized normal-loop counter.
        vec3 normal = vec3(0.0);
        for (int axis = 0; axis < 3; ++axis) {
            vec3 offset = vec3(0.0);
            offset[axis] = EPSILON;
            float plus = sceneDistance(p + offset);
            float minus = sceneDistance(p - offset);
            normal[axis] = plus - minus;
        }
        // Rescale before normalize so mediump does not underflow when squaring
        // the small finite differences.
        normal = normalize(normal / EPSILON + vec3(0.0, 0.0, 0.0001));
        float fresnel = 1.0 + dot(normal, ray);
        vec3 reflected = reflect(ray, normal);
        float denominator = max(abs(reflected.y), EPSILON);
        vec2 samplePoint = (p + reflected * ((5.0 - p.y) / denominator)).xz;

        // Stable L4 norm for the procedural sky: sqrt(length(C*C)).
        float scale = max(max(abs(samplePoint.x), abs(samplePoint.y)), EPSILON);
        vec2 q = samplePoint / scale;
        float skyDistance = scale * sqrt(length(q * q)) + 1.0;
        float floorDistance = scale * length(q);
        vec3 environment = vec3(0.0);
        if (reflected.y > 0.0) {
            // Reversed smoothstep edges are undefined in GLSL ES.
            float sky = 1.0 - smoothstep(4.0, 5.0, skyDistance);
            environment = (500.0 * sky * skyDistance) * base;
        } else {
            environment = exp(-2.0 * floorDistance) * (base / EPSILON - 1.0);
        }
        shaded = fresnel * fresnel * environment
               + pow(max(1.0 + normal.y, 0.0), 5.0) * base;
    }

    color = vec4(sqrt(max(shaded + base / max(glow, EPSILON), vec3(0.0))), 1.0);
}
