// Based on https://www.shadertoy.com/view/N3yXRV and ethereal.glsl.
// Fourteen shapes dissolve through flowing, irregular clouds of turbulence.
// Spatially staggered morphing lets the next shape form in uneven patches.
// Hold the left mouse button and move the mouse to orbit around the shape.
//
// Cycle: tetrahedron, cube, octahedron, dodecahedron, icosahedron,
// cuboctahedron, rhombic dodecahedron, truncated cube, truncated octahedron,
// triangular prism, hexagonal prism, sphere, torus, capsule.

precision mediump float;

#define ETHER 0.05   // smoke at rest
#define TEMPO 1.00   // cycle speed
#define FACES 0.35   // face glow relative to edges
#define GLOW  1.00   // overall brightness
#define DIST  4.00   // camera distance
#define HOLD  6.5    // seconds on each shape (at tempo 1)
#define MORPH 2.1    // seconds per transition (at tempo 1)
#define WARP  0.65   // transition distortion strength
#define PATCH 0.24   // spatial variation in morph timing

#define PHI 1.6180340
#define K3  .5773503 // 1 / sqrt(3): normalizes diagonal plane normals

const int SHAPE_COUNT = 14;

// Track the two largest plane distances. The largest describes the surface;
// when both approach zero together, the sample is near a polyhedron's edge.
void push(inout vec2 distances, float planeDistance)
{
    if (planeDistance > distances.x) {
        distances.y = distances.x;
        distances.x = planeDistance;
    } else {
        distances.y = max(distances.y, planeDistance);
    }
}

// Add the relevant sign variants of a plane normal with one zero component.
// The caller supplies absolute coordinates, so the fourth sign combination
// cannot be one of the two largest distances.
void pair(inout vec2 distances, vec2 coordinates, vec2 normal, float radius)
{
    normal = normalize(normal);
    push(distances, dot(coordinates, normal) - radius);
    push(distances, dot(coordinates, normal * vec2(1, -1)) - radius);
    push(distances, dot(coordinates, normal * vec2(-1, 1)) - radius);
}

// Add the relevant diagonal planes with normals of the form (+/-1,+/-1,+/-1).
void octa(inout vec2 distances, vec3 absolutePosition, float radius)
{
    vec3 a = absolutePosition;
    push(distances, ( a.x + a.y + a.z) * K3 - radius);
    push(distances, ( a.x + a.y - a.z) * K3 - radius);
    push(distances, ( a.x - a.y + a.z) * K3 - radius);
    push(distances, (-a.x + a.y + a.z) * K3 - radius);
}

// Axis-aligned planes provide cube faces and truncate other polyhedra.
void boxPlanes(inout vec2 distances, vec3 absolutePosition, float halfSize)
{
    push(distances, absolutePosition.x - halfSize);
    push(distances, absolutePosition.y - halfSize);
    push(distances, absolutePosition.z - halfSize);
}

// Build a regular polygon in the xz plane, then cap it above and below.
// sideRadius is the center-to-face distance, not the center-to-corner distance.
void prismPlanes(inout vec2 distances, vec3 position, int sides, float sideRadius, float halfHeight)
{
    push(distances, position.y - halfHeight);
    push(distances, -position.y - halfHeight);
    for (int side = 0; side < sides; ++side) {
        float angle = 6.2831853 * float(side) / float(sides);
        vec2 normal = vec2(cos(angle), sin(angle));
        push(distances, dot(position.xz, normal) - sideRadius);
    }
}

// Each shape returns (surface distance, runner-up plane distance, edge weight).
// Smooth shapes have no intersecting face planes, so their edge weight is zero.
// This prevents the sphere, torus, and capsule from acquiring fake edge glow.
vec3 smoothShape(float surfaceDistance)
{
    return vec3(surfaceDistance, surfaceDistance, 0.0);
}

vec3 solid(vec3 position, int id)
{
    vec3 a = abs(position);

    // A finite sentinel that fits mediump; all actual plane distances in the
    // visible scene are much smaller in magnitude.
    vec2 distances = vec2(-10000.0);

    // The original five Platonic solids.
    if (id == 0) { // Tetrahedron: four triangular faces.
        float radius = 0.62;
        push(distances, dot(position, vec3( 1, 1, 1)) * K3 - radius);
        push(distances, dot(position, vec3( 1,-1,-1)) * K3 - radius);
        push(distances, dot(position, vec3(-1, 1,-1)) * K3 - radius);
        push(distances, dot(position, vec3(-1,-1, 1)) * K3 - radius);
    }
    else if (id == 1) { // Cube: six square faces.
        boxPlanes(distances, a, 1.0);
    }
    else if (id == 2) { // Octahedron: eight triangular faces.
        octa(distances, a, 1.0);
    }
    else if (id == 3) { // Dodecahedron: twelve pentagonal faces.
        pair(distances, a.yz, vec2(1, PHI), 1.3);
        pair(distances, a.xy, vec2(1, PHI), 1.3);
        pair(distances, a.zx, vec2(1, PHI), 1.3);
    }
    else if (id == 4) { // Icosahedron: twenty triangular faces.
        octa(distances, a, 1.3);
        pair(distances, a.yz, vec2(PHI, 1.0 / PHI), 1.3);
        pair(distances, a.xy, vec2(PHI, 1.0 / PHI), 1.3);
        pair(distances, a.zx, vec2(PHI, 1.0 / PHI), 1.3);
    }
    // New combinations of face planes produce additional faceted shapes.
    else if (id == 5) { // Cuboctahedron: squares and triangles.
        boxPlanes(distances, a, 1.1);
        octa(distances, a, 2.2 * K3);
    }
    else if (id == 6) { // Rhombic dodecahedron: twelve diamond-shaped faces.
        pair(distances, a.xy, vec2(1, 1), 1.05);
        pair(distances, a.yz, vec2(1, 1), 1.05);
        pair(distances, a.zx, vec2(1, 1), 1.05);
    }
    else if (id == 7) { // Truncated cube: octagons with triangular corners.
        boxPlanes(distances, a, 1.0);
        octa(distances, a, (1.0 + sqrt(2.0)) * K3);
    }
    else if (id == 8) { // Truncated octahedron: hexagons and squares.
        boxPlanes(distances, a, 1.3);
        octa(distances, a, 1.95 * K3);
    }
    else if (id == 9) { // Triangular prism.
        prismPlanes(distances, position, 3, 0.65, 1.0);
    }
    else if (id == 10) { // Hexagonal prism.
        prismPlanes(distances, position, 6, 1.12, 0.9);
    }
    // Curved shapes give the cycle a different silhouette, not just more faces.
    else if (id == 11) { // Sphere.
        return smoothShape(length(position) - 1.35);
    }
    else if (id == 12) { // Torus: a ring around the y axis.
        vec2 ringPosition = vec2(length(position.xz) - 1.0, position.y);
        return smoothShape(length(ringPosition) - 0.38);
    }
    else { // Capsule: a vertical segment with rounded ends.
        vec3 capsulePosition = position;
        capsulePosition.y -= clamp(capsulePosition.y, -0.8, 0.8);
        return smoothShape(length(capsulePosition) - 0.62);
    }

    return vec3(distances, 1.0);
}

// Sine-free vector hash. Keep intermediate values small enough for mediump;
// unlike large sine hashes, this also behaves well on mobile GLES hardware.
vec3 hash33(vec3 p)
{
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
}

// Four-corner tetrahedral value noise instead of eight-corner trilinear
// noise: half as many hashes in the ray loop. Sorting the fractional axes
// selects one of six tetrahedra sharing the cube's main diagonal. Adjacent
// tetrahedra agree along their boundaries, so the field stays continuous.
// Cubic easing is cheaper than quintic; derivative seams inside each cube
// are the quality tradeoff, softened here by the second, domain-warped layer.
vec3 flowNoise(vec3 p)
{
    vec3 cell = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * (3.0 - 2.0 * f);
    // Explicit tie-breaking keeps exact diagonal samples valid too.
    vec3 order = vec3(f.x >= f.y ? 1.0 : 0.0,
                      f.y >= f.z ? 1.0 : 0.0,
                      f.z >  f.x ? 1.0 : 0.0);
    vec3 first = min(order, 1.0 - order.zxy);
    vec3 second = max(order, 1.0 - order.zxy);
    float largest = max(u.x, max(u.y, u.z));
    float smallest = min(u.x, min(u.y, u.z));
    float middle = dot(u, second - first);
    vec3 a = hash33(cell);
    vec3 b = hash33(cell + first);
    vec3 c = hash33(cell + second);
    vec3 d = hash33(cell + 1.0);
    return 2.0 * (a + largest * (b - a) + middle * (c - b)
                   + smallest * (d - c)) - 1.0;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord)
{
    vec2 screenPosition = (2.0 * fragCoord - iResolution.xy) / iResolution.y;
    float time = iTime;

    // Hold each shape, then dissolve into the next. SHAPE_COUNT controls both
    // indices so the capsule transitions back to the tetrahedron at the wrap.
    float cycle = time * TEMPO / (HOLD + MORPH);
    float cycleIndex = floor(cycle);
    int shapeA = int(mod(cycleIndex, float(SHAPE_COUNT)));
    int shapeB = int(mod(cycleIndex + 1.0, float(SHAPE_COUNT)));
    float progress = clamp((fract(cycle) * (HOLD + MORPH) - HOLD) / MORPH, 0.0, 1.0);
    float blend = smoothstep(0.0, 1.0, progress);
    // Uniform across the screen: avoid evaluating the next shape throughout
    // the hold (roughly three quarters of the cycle).
    bool morphing = progress > 0.0;

    // Preserve the original automatic orbit and optional mouse control.
    bool dragging = iMouse.z > 0.0;
    vec2 mouse = iMouse.xy / iResolution.xy;
    float yaw = dragging ? (mouse.x - 0.5) * 6.2832 : 0.6 + 0.4 * sin(time * 0.13);
    float pitch = dragging ? (mouse.y - 0.5) * 2.8 : 0.35 + 0.1 * sin(time * 0.21);

    vec3 camera = DIST * vec3(cos(pitch) * sin(yaw), sin(pitch), cos(pitch) * cos(yaw));
    vec3 forward = normalize(-camera);
    vec3 right = normalize(cross(forward, vec3(0, 1, 0)));
    vec3 up = cross(right, forward);
    vec3 ray = normalize(screenPosition.x * right + screenPosition.y * up + 1.8 * forward);

    // Turbulence and swelling peak halfway through each transition, then settle
    // back down so each new shape remains recognizable during its hold.
    float burst = sin(3.14159 * blend);
    burst *= burst;
    float scale = 1.0 + 0.18 * burst;
    // A new noise region for every transition, including later full cycles.
    // The seed changes only during a hold, when the transition noise is absent.
    vec3 transitionSeed = 24.0 * hash33(vec3(mod(cycleIndex, 1024.0), 7.3, 19.1));
    vec3 drift = vec3(0.37, -0.29, 0.23) * time;
    float hueA = shapeA == 4 ? 0.35 : float(shapeA) * 1.1;
    float hueB = shapeB == 4 ? 0.35 : float(shapeB) * 1.1;
    float hue = mix(hueA, hueB, blend);

    float rayDepth = fract(52.98 * fract(dot(fragCoord, vec2(0.0671, 0.0058)))) * 0.2;
    float cosYaw = cos(time * 0.3), sinYaw = sin(time * 0.3);
    float cosPitch = cos(time * 0.17), sinPitch = sin(time * 0.17);
    vec3 glow = vec3(0.0);

    for (int sampleIndex = 0; sampleIndex < 90; ++sampleIndex) {
        vec3 position = camera + rayDepth * ray;
        position.xz = vec2(position.x * cosYaw - position.z * sinYaw,
                           position.x * sinYaw + position.z * cosYaw);
        position.yz = vec2(position.y * cosPitch - position.z * sinPitch,
                           position.y * sinPitch + position.z * cosPitch);
        position /= scale;

        // Broad eddies bend the coordinates of a finer noise field, breaking
        // up the regular waves and producing tendrils and small folding pockets.
        vec3 eddies = flowNoise(position * 1.45 + drift);
        position += ETHER * eddies;
        float localBlend = blend;
        if (burst > 0.001) {
            vec3 detail = flowNoise(position * 3.2 + 1.7 * eddies
                                   + transitionSeed - drift * 1.3);
            position += WARP * burst * (0.75 * eddies + 0.4 * detail);
            // Offset progress, not the final blend: both endpoints still settle
            // exactly onto the unmodified shape, without stray remnants.
            localBlend = smoothstep(0.0, 1.0,
                clamp(progress + PATCH * burst * detail.z, 0.0, 1.0));
        }

        vec3 shape = solid(position, shapeA);
        if (morphing) {
            shape = mix(shape, solid(position, shapeB), localBlend);
        }
        vec2 distances = shape.xy * scale;
        float edgeWeight = shape.z;
        float faceDistance = abs(distances.x);
        float edgeDistance = abs(length(distances) - 0.02);

        // Smooth shapes use only their surface distance. During a transition,
        // edge glow fades in or out along with the interpolated shape.
        float nearestFeature = mix(faceDistance, min(faceDistance, edgeDistance), edgeWeight);
        rayDepth += 0.012 + 0.5 * nearestFeature;
        vec3 color = cos(vec3(6, 1, 2) + hue + length(position) * 0.8) + 1.0;
        float faceGlow = FACES / (0.02 + faceDistance * 0.5);
        float edgeGlow = edgeWeight / (0.012 + edgeDistance * 0.5);
        glow += color * (faceGlow + edgeGlow);
        if (rayDepth > DIST + 4.0) break;
    }

    // Preserve the soft highlight compression and darkened screen corners.
    glow = tanh(glow * GLOW / 1500.0) * (1.0 - 0.15 * dot(screenPosition, screenPosition));
    fragColor = vec4(glow, 1.0);
}
