# Hardware-Filtered Noise LUT (`assets/noise_lut_256.png`)

Volumetric GLSL shaders (raymarched clouds, flames, smoke, nebulae) spend most of their frame time evaluating 2D and 3D value noise inside tight march loops. On Raspberry Pi 5's Broadcom **VideoCore VII (V3D 7.1)** GPU (4 slices, 16 QPUs, 4 TMUs), procedural hash-based noise consumes ALU/SFU cycles and high temporary register counts—often capping occupancy at **2 threads** instead of **4 threads**.

Offloading lattice interpolation to V3D's parallel bilinear **Texture Mapping Unit (TMU)** via a shared 256×256 RGBA8 noise LUT replaces 4–8 corner hashes + bilinear/trilinear ALU mixes with a **single `textureLod(..., 0.0)` fetch**.

---

## Asset & Channel Layout

- **Texture:** `assets/noise_lut_256.png` (256×256 linear RGBA8, no `sRGB`/`gAMA` chunks)
- **Generator / Verifier:** `bin/generate_noise_lut.py` (deterministic Python 3 stdlib-only, SplitMix64 + Fisher–Yates uniform histogram shuffle)

```bash
./bin/generate_noise_lut.py          # regenerate assets/noise_lut_256.png (byte-for-byte deterministic)
./bin/generate_noise_lut.py --verify # audit exact (37, 17) shift invariance, uniformity, and z-slice continuity
```

| Channel | Content | Purpose |
|---|---|---|
| **`R`** | Primary uniform 256×256 white noise plane | 2D noise (`noise2D`), 3D slice `z + 1` |
| **`G`** | `R((x - 37) & 255, (y - 17) & 255)` | 3D slice `z` partner for `R` (IQ shifted-slice packing) |
| **`B`** | Secondary decorrelated uniform 256×256 white noise plane | Independent 2nd 2D channel (`noise2D_2`), 3D slice `z + 1` |
| **`A`** | `B((x - 37) & 255, (y - 17) & 255)` | 3D slice `z` partner for `B` (enables 1-tap `vec2` 3D noise) |

### Why this works with `src/runtime_media.c`

`src/runtime_media.c` auto-loads sibling `<shader_basename>.channel0`..`.channel3` files with:
- Direct top-down RGBA8 upload (`PNG row y -> OpenGL texel y`, linear `[0, 1]`, no gamma conversion)
- `GL_TEXTURE_WRAP_S/T = GL_REPEAT` (seamless toroidal tiling across 256×256 boundaries)
- `GL_TEXTURE_MIN_FILTER = GL_LINEAR_MIPMAP_LINEAR`, `GL_TEXTURE_MAG_FILTER = GL_LINEAR`
- `iChannelResolution[0] = vec3(256.0, 256.0, 1.0)`

Wire a shader to the shared LUT by adding a relative sibling symlink:

```bash
ln -s ../assets/noise_lut_256.png shaders/<my_shader>.channel0
```

---

## Copy-Pasteable GLSL Helpers

> **Important rules for exact filtering:**
> 1. **Always add `+ 0.5` before multiplying by `1.0 / 256.0`** so integer lattice points land on exact texel centers.
> 2. **Always use `textureLod(iChannel0, uv, 0.0)`** (never `texture(...)`) so mip level 0 is sampled explicitly; mipmapping blends adjacent texels from different Z slices and introduces slice seams.
> 3. **Use `.yx` (i.e. `G` then `R`) for slice `(z, z + 1)`** when advancing `uv` by `+vec2(37.0, 17.0) * p.z`: at `p.z = k`, `R(uv(k))` equals `G(uv(k + 1))` identically across every integer Z plane and wrap boundary.

### 1-Channel 2D Value Noise (`[0, 1]`, 1 TMU tap)

```glsl
float noise2D(vec2 x) {
    vec2 p = floor(x);
    vec2 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return textureLod(iChannel0, (p + f + 0.5) * (1.0 / 256.0), 0.0).r;
}
```

### 2-Channel Decorrelated 2D Value Noise (`[0, 1]^2`, 1 TMU tap)

```glsl
vec2 noise2D_2(vec2 x) {
    vec2 p = floor(x);
    vec2 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return textureLod(iChannel0, (p + f + 0.5) * (1.0 / 256.0), 0.0).rb;
}
```

### 1-Channel 3D Value Noise (`[0, 1]`, 1 TMU tap)

```glsl
float noise3D(vec3 x) {
    vec3 p = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    vec2 uv = (p.xy + vec2(37.0, 17.0) * p.z) + f.xy;
    vec2 rg = textureLod(iChannel0, (uv + 0.5) * (1.0 / 256.0), 0.0).yx;
    return mix(rg.x, rg.y, f.z);
}
```

*(For signed `[-1, 1]` noise use `mix(rg.x, rg.y, f.z) * 2.0 - 1.0`. To match the variance of `sin(...)` hashes with std `1/sqrt(2)`, use `(mix(rg.x, rg.y, f.z) - 0.5) * 2.45`.)*

### 2-Channel Decorrelated 3D Value Noise (`[0, 1]^2`, 1 TMU tap)

Ideal for 3D domain warping, curl offsets, or dual-field density + color modulation in a single TMU operation:

```glsl
vec2 noise3D_2(vec3 x) {
    vec3 p = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    vec2 uv = (p.xy + vec2(37.0, 17.0) * p.z) + f.xy;
    vec4 t = textureLod(iChannel0, (uv + 0.5) * (1.0 / 256.0), 0.0);
    return mix(t.ga, t.rb, f.z);
}
```

---

## 3D Packed Gyroid Strip LUT (`assets/gyroid_lut_1024x32.png`)

For periodic multi-octave trigonometric volumes like `shaders/clouds4.glsl` (Protean clouds), pre-baking **2 warped gyroid octaves per texel** into a 1D horizontal Z-slice strip offloads 6 density octaves + 2 shadow octaves into **3–4 TMU taps** total:

- **Texture:** `assets/gyroid_lut_1024x32.png` (`1024×32` linear RGBA8 = **128 KiB**)
- **Generator / Verifier:** `bin/generate_gyroid_lut.py` (`./bin/generate_gyroid_lut.py --verify`)
- **Sizing rationale on V3D 7.1:** `32 Z-slices × 32×32` (`128 KiB`) stays resident in V3D 7.1's L2T texture cache (**108.0 FPS** on `clouds4.glsl`), whereas doubling to `64×64×32` (`2048×64` = **512 KiB**) spills L2T and drops to **52.9 FPS** with visually identical output. The 1D strip layout eliminates 2D tile division/modulo and lets `GL_REPEAT` wrap Y natively without Y guard padding; each 32-texel X tile packs 30 periodic samples (`lx = 1..30`) + 2 wrap guard texels (`lx = 0`, `lx = 31`) for zero cross-tile bilinear bleed.

| Channel | Content |
|---|---|
| **`R` / `G`** | 2-octave warped Protean gyroid billow at slice `z` and `(z + 1) % 32` |
| **`B` / `A`** | Sharpened 2-octave fibrous filament ridge at slice `z` and `(z + 1) % 32` |

```glsl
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
```

---

## Raspberry Pi 5 (V3D 7.1) Benchmarks

Measured offscreen at `192×192`, `--fps 200 --speed 5 --frames 150 --warmup 15`, with `V3D_DEBUG=shaderdb MESA_SHADER_CACHE_DISABLE=true` on an idle Pi 5 (960 MHz V3D):

| Shader | Before | After | Speedup | Fragment `shaderdb` (Before → After) |
|---|---|---|---|---|
| `shaders/clouds.glsl` | 44.12 ms/f (**22.7 FPS**) | 14.32 ms/f (**69.8 FPS**) | **3.08×** | 620 inst, **2 threads**, 64 temps → 326 inst, **4 threads**, 32 temps, 0:0 spills |
| `shaders/flame.glsl` | 19.56 ms/f (**51.1 FPS**) | 6.94 ms/f (**144.1 FPS**) | **2.82×** | 720 inst, **2 threads**, 56 temps → 176 inst, **4 threads**, 32 temps, 0:0 spills |
| `shaders/fluff.glsl` | 35.36 ms/f (**28.3 FPS**) | 15.65 ms/f (**63.9 FPS**) | **2.26×** | 592 inst, 2 threads, 64 temps → 476 inst, 2 threads, 64 temps, 0:0 spills *(also fixed broken 96×96 out-of-bounds `texelFetch`)* |
| `shaders/clouds4.glsl` | 15.31 ms/f (**65.3 FPS**) | 9.26 ms/f (**108.0 FPS**) | **1.65×** | 880 inst, 2 threads, 265 uniforms → 607 inst, 2 threads, 167 uniforms, 0:0 spills, 0 sfu-stalls (`1024×32` gyroid LUT) |
| `shaders/clouds-b.glsl` | 11.33 ms/f (**88.3 FPS**) | 8.19 ms/f (**122.1 FPS**) | **1.38×** | 926 inst, 2 threads, 1 sfu-stall → 693 inst, 2 threads, **0 sfu-stalls**, 0:0 spills |
