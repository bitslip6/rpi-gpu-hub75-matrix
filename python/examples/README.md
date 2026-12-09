# Python Starter Examples (`python/examples/`)

Four tiny, self-contained templates you can run immediately (defaulting to `-W 64 -H 64 --gpio`;
pass `--offscreen` to run without panels) and copy straight into your own project. Each script
prints its active display configuration and common hardware/output CLI options on startup.

## Common Hardware & Output Options (All 4 Starters)

- **Dimensions & panel grid:** `-W`/`--width` (default `64`), `-H`/`--height` (default `64`), `--panel-width`, `--panel-height`, `-c`/`--chains`, `-p`/`--ports`
- **Frame rate & brightness:** `-f`/`--fps` (default `60`, range `1..200`), `-b`/`--brightness` (default `120`, range `0..254`)
- **Hardware BCM & timing:** `--pwm-bits` (`1..11`, default `11`), `--pio-oe` (Pi 5 RP1 PIO hardware OE pulses), `--output-mode` (`plane-major` | `row-major` | `equal-slot`)
- **Panel wiring & shader quality:** `--panel-order` (`rgb` | `rbg` | `grb` | `gbr` | `brg` | `bgr`), `--mapping` (`none` | `flip` | `mirror` | `mirror-flip`), `--fxaa` / `--no-fxaa` (`03_shader.py` and `04_video.py` with `--crt`/`--shader`)
- **Output target:** `--gpio` (default) or `--offscreen`

## Which Pattern Should I Pick?

| Starter | API Pattern | Best For | Where Rendering Runs |
| --- | --- | --- | --- |
| [`01_pixel_buffer.py`](01_pixel_buffer.py) | `display.upload_frame(buf)` | Custom Python art, NumPy arrays, Pillow `ImageDraw`, cameras, Matplotlib/OpenCV frames | Python creates RGBA bytes; C converts to BCM & scans GPIO |
| [`02_draw_and_text.py`](02_draw_and_text.py) | `DrawList` + `Font` + `Text` + `display.play()` | Dashboards, status boards, tickers, shapes + crisp scrolling SDF text with zero Python frame loop | 100% native C at full display FPS |
| [`03_shader.py`](03_shader.py) | `display.play_shader(..., fxaa=True, overlay=...)` | 60–120 FPS generative visuals (Shadertoy GLSL) with live Python text updates (`label.text = ...`) | OpenGL ES GPU + native C overlay |
| [`04_video.py`](04_video.py) | `display.play_video(..., shader=..., fxaa=True)` | Looping MP4/MKV/MOV clips, animations, or retro CRT post-processing (`shaders/retro_tv.glsl`) | FFmpeg + optional OpenGL ES GPU shader |

## Quick Run on Raspberry Pi 5 Panels (`--gpio` is the default)

Launch with **`taskset -c 0-2`** so render/decoder threads stay off isolated CPU 3:

```bash
# Guided overview & interactive launcher
python3 python/examples/quickstart.py

# 1. Push a Python RGBA buffer (defaults to 64x64; auto-uses NumPy if installed)
taskset -c 0-2 python3 python/examples/01_pixel_buffer.py

# 2. Native 2D DrawList + scrolling SDF text (defaults to 64x64)
taskset -c 0-2 python3 python/examples/02_draw_and_text.py --text "STATUS: ONLINE"

# 3. GLSL shader with FXAA + live clock text overlay (requires GPU build)
taskset -c 0-2 python3 python/examples/03_shader.py --shader shaders/cartoon.glsl

# 4. Local video with optional CRT post-process shader (requires GPU+FFmpeg build)
taskset -c 0-2 python3 python/examples/04_video.py /path/to/clip.mp4 --crt --preserve-aspect

# Multi-panel grid (e.g. 3x3 of 64x64 panels = 192x192):
taskset -c 0-2 python3 python/examples/03_shader.py -W 192 -H 192 -f 60 -b 120
```

## Running Without Panels (`--offscreen`)

Pass `--offscreen` on any Linux host to test or capture a PNG snapshot without touching GPIO:

```bash
python3 python/examples/01_pixel_buffer.py --offscreen --snapshot plasma.png
python3 python/examples/02_draw_and_text.py --offscreen --text "STATUS: ONLINE"
python3 python/examples/03_shader.py --offscreen --shader shaders/cartoon.glsl
```

## Next Steps

- **Full CLI with dashboard, bloom, camera mode, stdin text streaming:** `python3 -m hub75gpu --help`
- **Full Python API reference (3D scenes, `Image`, per-panel calibration, weighted BCM):** [`python/README.md`](../README.md)
- **Standalone C starter examples (`examples/c_*.c`):** [`examples/`](../../examples/)
