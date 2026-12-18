# rpi-gpu-hub75-matrix

A high-refresh-rate **C library** and **typed Python package** (`hub75gpu`) for driving **HUB75 RGB LED matrix panels** on **Raspberry Pi 5**.

Render **Shadertoy-compatible OpenGL ES shaders**, **FFmpeg video**, **crisp SDF text overlays**, **2D/3D graphics**, or **custom pixel buffers** (C arrays, NumPy, Pillow) at up to 3 parallel ports × 6 chained panels (`384×192`).

| `shaders/cartoon.glsl` | `shaders/skull.glsl` |
| :---: | :---: |
| ![Cartoon Shader Demo](assets/cartoon2.avif) | ![Skull Shader Demo](assets/skull2.avif) |
| **`shaders/rainforest.glsl`** | **`shaders/voronoi.glsl` (video)** |
| ![Rainforest Shader Demo](assets/rainforest2.avif) | [![Shader Demo Video](https://img.youtube.com/vi/1Jd2xxN-WbU/0.jpg)](https://www.youtube.com/watch?v=1Jd2xxN-WbU) |

---

## Table of Contents

- [Features](#features)
- [Hardware & System Setup](#hardware--system-setup)
- [Building & Installing](#building--installing)
- [Running the C CLI (`example_runtime`)](#running-the-c-cli-example_runtime)
- [Running the Python CLI (`python -m hub75gpu`)](#running-the-python-cli-python--m-hub75gpu)
- [Creating New Shaders](#creating-new-shaders)
- [Rendering Text](#rendering-text)
- [Building Your Own Program from the Examples](#building-your-own-program-from-the-examples)
- [Troubleshooting](#troubleshooting)
- [Further Documentation](#further-documentation)

---

## Features

- **Raspberry Pi 5 RP1/RIO Hardware Scanner:** Atomic GPIO output with 11-bit **weighted Binary Code Modulation (BCM)**, CIE L\* perceptual color curves, optional **RP1 PIO DMA hardware OE timing** (`--pio-oe`), and flicker-free **camera recording mode** (`--camera-mode`)Fas.
- **GPU Shader Engine (OpenGL ES 3.1):** Runs Shadertoy-style GLSL fragment shaders directly on the V3D GPU with 10-bit (`RGB10A2`) internal color, optional **FXAA** anti-aliasing, **GPU bloom**, and up to 4 texture channels (`iChannel0`–`iChannel3`).
- **10 Bit RGB Shader:** uses RGBA 10/10/10/2 bits for GPU buffers which deliver amazingly clear gradients in 32BPP.
- **FXAA Antialiasing:** Fast approximate anti-aliasing for reducing jagged edges on shader ouptuts.
- **Compositor:** Read floatpoint compositor allows layering effects with smooth transitions.
- **PIO OE:** Uses thet programmable IO (PIO) on the pi5 for the output enable pin allowing for CPU driven RIO at 20Mhz while delivering rock solid visuals
- **Bloom Filter:** Supports configurable bloom filter for improved visual output quality
- **Hardware-Friendly Video Playback:** Local video playback via **FFmpeg** (`.mp4`, `.mkv`, `.mov`, etc.) with aspect-ratio preservation and optional real-time **video post-processing shaders** (such as CRT scanlines).
- **SDF Text Overlays:** Crisp, anti-aliased Signed Distance Field text with custom colors, outlines, scrolling, sine-wave animation, and live stdin streaming — composited over shaders, video, or CPU frames.
- **C & Python APIs:** Modern C runtime API (`include/hub75_runtime.h`, ABI 8) and thin, typed Python bindings (`hub75gpu`) where C handles frame pacing, BCM encoding, and GPIO while Python describes content.
- **Offscreen Development:** Run every CLI, example, and test with `--offscreen` on any Linux machine (x86_64 or ARM64) without panels or GPIO, and dump frames to PNG (`--dump-png`). (useful for agent work)

---

## Hardware & System Setup

- **Recommended target:** **Raspberry Pi 5** running **Raspberry Pi OS Lite (64-bit)** (headless OS avoids desktop compositor jitter).
- **Adapter board:** Defaults to the [hzeller active 3-port HUB75 board](https://www.electrodragon.com/product/rgb-matrix-panel-drive-board-raspberry-pi/) (`HZELLER_HAT`). For Adafruit HATs, pass a compile-time flag:
  - Single-port Adafruit HAT: `make EXTRA_CFLAGS="-DADA_HAT=1"`
  - Triple-port Adafruit HAT: `make EXTRA_CFLAGS="-DADA_3HAT=1"`
- **No panels yet?** Skip the Pi 5 setup below and pass `--offscreen` to any command.

### One-Time Raspberry Pi 5 Setup (for Physical Panels)

The weighted BCM scanner pins itself to **CPU 3** to eliminate refresh jitter. Run the reversible setup script to isolate CPU 3 and verify permissions:

```bash
sudo ./configure-system.py --dry-run   # preview changes
sudo ./configure-system.py             # apply CPU3 isolation, then reboot
```

*(Revert anytime with `sudo ./configure-system.py --restore`.)*

Add your user to the `gpio` group so you can access `/dev/gpiomem0` and `/dev/pio0` without `sudo`:

```bash
sudo usermod -aG gpio "$USER"          # log out and back in to take effect
```

---

## Building & Installing

### 1. Install System Dependencies

```bash
sudo apt update
sudo apt install -y build-essential pkg-config python3-dev python3-venv  libpng-dev libjpeg-dev libgles2-mesa-dev libgbm-dev libegl1-mesa-dev  libavcodec-dev libavformat-dev libswscale-dev libavutil-dev
```

> **CPU-only builds:** If you don't need GLSL shaders or FFmpeg video, `build-essential pkg-config libpng-dev libjpeg-dev` is sufficient.

### 2. Compile the C Library & CLI

```bash
# Build shared libraries: librpihub75.so (CPU) and librpihub75_gpu.so (GPU + FFmpeg)
make -j4

# Build the full native CLI (./build/release/example_runtime)
make example-runtime

# Build the standalone C starter examples (c_pixel_buffer, c_shader, c_video)
make examples

# Optional: install headers, libraries, and pkg-config files to /usr/local
sudo make install && sudo ldconfig
```

### 3. Install the Python Package (`hub75gpu`, Python 3.10+)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./python
```

The installer auto-detects GLES/FFmpeg and builds the GPU backend when available (otherwise falling back to CPU). To force a specific backend:

```bash
HUB75_BACKEND=gpu python -m pip install --no-cache-dir --force-reinstall ./python
# or
HUB75_BACKEND=cpu python -m pip install --no-cache-dir --force-reinstall ./python
```

### 4. Verify Your Setup (`--doctor`)

Run the read-only preflight check (never touches GPIO):

```bash
./build/release/example_runtime --doctor
# or
python -m hub75gpu --doctor
```

---

## Running the C CLI (`example_runtime`)

> **Important on Pi 5:** Always launch physical GPIO runs with **`taskset -c 0-2`** so render and decoder threads stay off isolated CPU 3. Add `--offscreen` to test without panels.

```bash
# Safe offscreen smoke test (3 seconds, live terminal dashboard)
./build/release/example_runtime --offscreen -W 128 -H 64 -t "Hello HUB75!" --seconds 3 -v

# Run a GLSL shader 120fps on a 3x3 grid of 64x64 panels (192x192)
taskset -c 0-2 ./build/release/example_runtime -W 192 -H 192 -b 120 -f 120 -i shaders/cartoon.glsl -v

# 11 bit color Shader with PIO shutter sync, FXAA anti-aliasing, 3x dithering, GPU bloom, and 1.5x speed
taskset -c 0-2 ./build/release/example_runtime -W 192 -H 192 -b 128 --pwm-bits 11 -i shaders/ethereal-3.3-c.glsl --fxaa -s 1.5 --pio-oe -v -d 2 --bloom 0.6 --bloom-threshold 0.8

# 11 bit color Shader with scrolling text
taskset -c 0-2 ./build/release/example_runtime -W 192 -H 192 -b 128 --pwm-bits 11 -i shaders/ethereal-3.3-c.glsl --fxaa -s 1.5 --pio-oe -v -d 2 --bloom 0.6 --bloom-threshold 0.8

# Loop a video with aspect ratio preserved and a CRT post-process shader
taskset -c 0-2 ./build/release/example_runtime -W 192 -H 192 -b 100 -i /path/to/clip.mp4 -l --preserve-aspect --video-shader shaders/retro_tv.glsl --fxaa -v

# best Camera-friendly mode is reduce pwm-bits to 8 or 9 (eliminates rolling-shutter banding when filming panels)
taskset -c 0-2 ./build/release/example_runtime -W 192 -H 192 -b 80 -i shaders/cartoon.glsl --camera-mode --pwm-bits 9 --pio-oe -v

# render text ...., 64px high, 80px down, 60px / second, bold text: 133%, 20% black output, 0.5 normal letter spacing, with a vertical sine wave applied 1.1 frequency, 7px amplitude 6px / second
taskset -c 0-2 ./build/release/example_runtime -W 192 -H 192 -b 24 --pwm-bits 11 -i shaders/ethereal-3.3-c.glsl --pio-oe -v -d 2 --bloom 0.6 --bloom-threshold 0.8 -s 1.5  --text "To shade - or not to shade..." --text-size 64 --text-y 80 --text-speed 60 --text-weight 1.33 --text-outline-width 0.2 --text-tracking -.5 --text-outline-color 000000 --text-sine 1.1:7:6
```

Run `./build/release/example_runtime --help` for common options or `--help-all` for every flag.

---

## Running the Python CLI (`python -m hub75gpu`)

The Python CLI exposes the **exact same flags and defaults** as `example_runtime`:

```bash
# Offscreen test
python -m hub75gpu --offscreen -W 128 -H 64 -t "Hello from Python!" --seconds 3 -v

# Physical Pi 5 panels (192x192)
taskset -c 0-2 python -m hub75gpu -W 192 -H 192 -b 120 -i shaders/cartoon.glsl --fxaa -v

# Guided interactive launcher for the Python starter templates
python python/examples/quickstart.py
```

---

## Creating New Shaders

Shaders use the standard **Shadertoy** `mainImage` signature. The engine automatically prepends an `#version 310 es` / `precision mediump float` header and `main()` wrapper, so you only write `mainImage(...)` (and any helper functions).

### Available Uniforms

| Uniform | Type | Description |
| --- | --- | --- |
| `iResolution` | `vec3` | Output resolution `(width, height, 1.0)` |
| `iTime` | `float` | Elapsed playback time in seconds (scaled by `-s` / `--speed`) |
| `iTimeDelta` | `float` | Frame delta time in seconds |
| `iFrame` | `int` | Monotonic frame counter |
| `iDate` | `vec4` | `(year, month 0..11, day, seconds_since_midnight)` at shader start |
| `iChannel0`–`iChannel3` | `sampler2D` | Sibling texture channels (or live video frames on `iChannel0`) |
| `iChannelResolution[4]` | `vec3[4]` | Resolution of each bound channel texture |
| `iChannelTime[4]` | `float[4]` | Playback timestamp for `iChannel0` (during video post-processing) |

### Minimal Custom Shader (`shaders/my_plasma.glsl`)

```glsl
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = fragCoord / iResolution.xy;
    float wave = 0.5 + 0.5 * sin(uv.x * 8.0 + iTime * 2.0) * cos(uv.y * 8.0 - iTime);
    vec3 col = 0.5 + 0.5 * cos(iTime + uv.xyx + vec3(0.0, 2.0, 4.0));
    fragColor = vec4(col * wave, 1.0);
}
```

Test it immediately (offscreen with a PNG snapshot, or directly on panels):

```bash
# Offscreen preview saved to preview.png
./build/release/example_runtime --offscreen -W 128 -H 128 -i shaders/my_plasma.glsl --frames 60 --dump-png preview.png

# On physical Pi 5 panels
taskset -c 0-2 ./build/release/example_runtime -W 192 -H 192 -b 100 -i shaders/my_plasma.glsl --fxaa -v
```

### Adding Textures (`iChannel0`–`iChannel3`)

To bind a PNG or JPEG texture to `iChannel0`–`iChannel3`, place a sibling file next to your shader with the same base name and extension `.channel0` through `.channel3`:

```text
shaders/my_effect.glsl
shaders/my_effect.channel0   # PNG or JPEG bound to iChannel0 (GL_REPEAT + mipmaps)
shaders/my_effect.channel1   # PNG or JPEG bound to iChannel1
```

Sample it in GLSL with `texture(iChannel0, uv)`. Several ready-to-use noise and tile textures live in `assets/` (for example `assets/noise_lut_256.png` — see [docs/shader-noise-lut.md](docs/shader-noise-lut.md) for fast TMU noise techniques).

### Video Post-Processing Shaders

When you pass `--video-shader shaders/my_filter.glsl` alongside a video (`-i clip.mp4`), decoded video frames are automatically uploaded to `iChannel0` every frame:

```glsl
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = fragCoord / iResolution.xy;
    vec3 col = texture(iChannel0, uv).rgb;
    float scan = 0.85 + 0.15 * sin(fragCoord.y * 3.14159);
    fragColor = vec4(col * scan, 1.0);
}
```

---

## Rendering Text

Text uses precomputed **Signed Distance Field (SDF)** font atlases (`assets/roboto` is included). Text is rasterized only when its content or style changes, so scrolling and sine-wave animation run at full display FPS with minimal CPU overhead.

### From the CLI

```bash
# Static text on a black background
./build/release/example_runtime --offscreen -W 128 -H 64 -t "READY" --text-size 28 --text-position 12:18 --text-speed 0 --seconds 3

# Scrolling outlined text with a sine wave over a live shader
taskset -c 0-2 ./build/release/example_runtime -W 192 -H 192 -b 100 i aders/cartoon.glsl  -t "Hello HUB75!" --text-size 36 --text-y 76 --text-speed 64 --text-style roboto:1.2:80ff80:004080:0.1 --text-sine 2:10:1.2

# Stream live messages from stdin (blank line delimits each message)
printf 'Build passed\n\nDeploying...\n\n' |  ./build/release/example_runtime --offscreen -W 128 -H 64 -t - --text-size 24 --text-speed 0
```

Common text flags (full table in [examples/README-runtime.md](examples/README-runtime.md)):

- `-t, --text TEXT` — Message text (or `-` to read from stdin)
- `--font DIR` — SDF font directory (default: `assets/roboto`)
- `--text-size N` — Height in pixels (`1..256`, default `16`)
- `--text-position X:Y` / `--text-y N` — Starting coordinates
- `--text-speed N` — Scroll speed in pixels/sec (`0` = static)
- `--text-color RRGGBB[AA]` / `--text-outline-color RRGGBB[AA]` / `--text-outline-width N`
- `--text-style font:weight:color:outline_color:outline_width` — Compact style shorthand
- `--text-sine freq:amplitude:speed` — Vertical wave animation

### From Python (Live Updating Text Overlay)

```python
import time
import hub75gpu as h

config = h.DisplayConfig(
    width=128, height=64, chains=2, ports=1,
    output_mode=h.OutputMode.WEIGHTED_BCM_PLANE_MAJOR,
    brightness=100, offscreen=True,  # set False on Pi 5
)

font = h.Font("assets/roboto")
label = h.Text(
    font, "00:00:00", size=24, x=12, y=20,
    color=(255, 255, 255), outline_color=(0, 60, 120), outline_width=0.12,
)

with h.Display(config) as display:
    with display.play_shader("shaders/cartoon.glsl", fxaa=True, overlay=label):
        for _ in range(5):
            label.text = time.strftime("%H:%M:%S")
            time.sleep(1.0)
```

---

## Building Your Own Program from the Examples

The repository includes clean, self-contained starter templates for both C and Python. The fastest way to build a new app is to copy the template that matches your use case.

### C Starter Templates (`examples/`)

| Template | API Used | Best For |
| --- | --- | --- |
| [`examples/c_pixel_buffer.c`](examples/c_pixel_buffer.c) | `h75_runtime_upload_frame()` | Custom CPU graphics, procedural art, external frame sources |
| [`examples/c_shader.c`](examples/c_shader.c) | `h75_runtime_play_shader()` | GLSL shaders with FXAA and an SDF text overlay |
| [`examples/c_video.c`](examples/c_video.c) | `h75_runtime_play_file()` / `h75_runtime_play_video_shader()` | Local video playback with optional CRT shader (`--crt`) |

**Build and run the included C templates:**

```bash
make examples
./build/release/c_pixel_buffer --offscreen
taskset -c 0-2 ./build/release/c_shader -W 128 -H 128 -b 100
taskset -c 0-2 ./build/release/c_video /path/to/clip.mp4 --crt --preserve-aspect
```

**Turn one into your own standalone C program:**

```bash
# 1. Install the library & pkg-config files once
sudo make install && sudo ldconfig

# 2. Copy a starter template
cp examples/c_pixel_buffer.c my_app.c

# 3. Compile your app (use `rpihub75` instead of `rpihub75_gpu` for CPU-only apps)
gcc -O3 -Wall my_app.c $(pkg-config --cflags --libs rpihub75_gpu) -o my_app

# 4. Run it
./my_app --offscreen
# or on Pi 5 panels:
taskset -c 0-2 ./my_app -W 128 -H 64 -b 100
```

### Python Starter Templates (`python/examples/`)

| Template | API Pattern | Best For |
| --- | --- | --- |
| [`python/examples/01_pixel_buffer.py`](python/examples/01_pixel_buffer.py) | `display.upload_frame(buf)` | `bytearray`, NumPy arrays, Pillow images, OpenCV frames |
| [`python/examples/02_draw_and_text.py`](python/examples/02_draw_and_text.py) | `DrawList` + `Font` + `Text` | Dashboards, tickers, shapes + scrolling SDF text in native C |
| [`python/examples/03_shader.py`](python/examples/03_shader.py) | `display.play_shader(..., overlay=...)` | 60–120 FPS GLSL shaders with live Python text updates |
| [`python/examples/04_video.py`](python/examples/04_video.py) | `display.play_video(..., shader=...)` | Looping video clips with optional CRT shader |

**Run or copy a Python starter template:**

```bash
# Run any starter directly (offscreen with a PNG snapshot)
python python/examples/01_pixel_buffer.py --offscreen --snapshot out.png

# Run on Pi 5 panels
taskset -c 0-2 python python/examples/03_shader.py -W 128 -H 128 -b 100

# Copy into your own project (include `_common.py`, or replace it with `import hub75gpu as h`)
cp python/examples/01_pixel_buffer.py python/examples/_common.py ~/my_project/
```

---

## Troubleshooting

- **CPU 3 affinity error on startup:** Physical GPIO on Pi 5 requires CPU 3 to be isolated for the scanner. Run `--doctor`, apply `sudo ./configure-system.py` + reboot, and always prefix physical runs with `taskset -c 0-2`.
- **Permission denied on `/dev/gpiomem0` or `/dev/pio0`:** Run `sudo usermod -aG gpio "$USER"` and start a new login session.
- **`UnsupportedError` for shaders/video in Python:** Ensure the GLES/EGL/GBM and FFmpeg `-dev` packages are installed, then reinstall with `HUB75_BACKEND=gpu python -m pip install --no-cache-dir --force-reinstall ./python`.
- **`dimensions must be multiples of panel size`:** Single panels default to `64×64`. For `64×32` or `32×32` panels, pass `--panel-width` / `--panel-height` (or `-p` / `-c`).
- **Brightness scale:** `-b` / `--brightness` is `0..254` (`0` = off, `254` = maximum), not a percentage.
- **Camera banding when filming panels:** Enable `--camera-mode` (and `--pio-oe` on Pi 5).

---

## Further Documentation

- [Native Runtime CLI & Text Overlays](examples/README-runtime.md)
- [Python API Reference & Migration Guide](python/README.md)
- [Python Starter Examples Guide](python/examples/README.md)
- [Weighted BCM, Scanner Internals & Dashboard Metrics](docs/weighted-bcm.md)
- [Hardware-Filtered Shader Noise LUTs](docs/shader-noise-lut.md)
- [Pi 5 Host Isolation Setup (`configure-system.py`)](tests/README-configure-system.md)
- [Testing & CI Guide](TESTING.md)
