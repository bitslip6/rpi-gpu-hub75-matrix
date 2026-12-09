#!/usr/bin/env python3
"""Starter 03: Play a GPU GLSL shader with FXAA and a live-updating text overlay.

WHEN TO USE THIS PATTERN:
  Use `display.play_shader()` for rich, smooth 60-120 FPS generative visuals.
  OpenGL ES renders Shadertoy-style `.glsl` shaders natively on the Pi's GPU,
  while Python stays free to update live text (clock, metrics, alerts) anytime.

HOW TO RUN:
  # On a Raspberry Pi 5 panel (defaults to 64x64 --gpio; keep Python off CPU 3):
  taskset -c 0-2 python3 python/examples/03_shader.py --pio-oe

  # Try another shader from `shaders/` (e.g. cyber.glsl, lava.glsl, stars.glsl):
  taskset -c 0-2 python3 python/examples/03_shader.py --shader shaders/cyber.glsl

  # Without a panel (offscreen GPU test):
  python3 python/examples/03_shader.py --offscreen --snapshot shader.png
"""
from __future__ import annotations

import argparse
import sys
import time

# `_common` only parses CLI flags so this file stays focused on `hub75gpu`.
# In your own script, simply write: `import hub75gpu as h`
from _common import base_parser, build_config, h, print_banner, resolve_asset, run_duration


def main() -> None:
    # ------------------------------------------------------------------
    # STEP 1: Parse CLI options, check GPU support, and create `DisplayConfig`.
    # ------------------------------------------------------------------
    # Alternate (without CLI flags in your own app):
    #   cfg = h.DisplayConfig(width=64, height=64, fps=60, brightness=120,
    #                         output_mode=h.OutputMode.WEIGHTED_BCM_PLANE_MAJOR)
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--shader", default="shaders/cartoon.glsl", help="Shadertoy-style GLSL shader")
    p.add_argument("--font", default="assets/roboto", help="SDF font folder for live overlay")
    p.add_argument("--fxaa", action=argparse.BooleanOptionalAction, default=True,
                   help="GPU FXAA anti-aliasing (default: enabled; --no-fxaa to disable)")
    args = p.parse_args()

    # `capabilities()` inspects the compiled C library (`hub75_runtime_capabilities()`).
    # CPU-only builds (`HUB75_BACKEND=cpu`) report `shader: False` and raise
    # `h.UnsupportedError` if you call `play_shader()`.
    if not h.capabilities().get("shader"):
        sys.exit("Shader playback requires the GPU build: HUB75_BACKEND=gpu pip install ./python")

    cfg = build_config(args)
    print_banner(cfg, args, show_fxaa=True, fxaa_on=args.fxaa)
    duration = run_duration(cfg, args)
    shader_path = resolve_asset(args.shader)

    # ------------------------------------------------------------------
    # STEP 2: Build an optional 2D overlay DrawList composited over the GPU.
    # ------------------------------------------------------------------
    # Anything in `overlay` is drawn in C AFTER the GPU renders the shader frame.
    # Notice we do NOT call `.clear()` here — leaving the overlay transparent lets
    # the shader background show through everywhere except the text pixels.
    #
    # Alternate (shader-only with no overlay at all):
    #   overlay = None   # Pass overlay=None to skip CPU compositing completely
    overlay, label = None, None
    if h.capabilities().get("text"):
        # Loads the SDF font atlas into C (`h75_font_load`) scaled to ~1/4 display height.
        font = h.Font(resolve_asset(args.font), size=max(12, cfg.height // 4))
        # Static text (`speed=0` by default) placed at pixel (4, 4).
        # Alternate (scrolling overlay): pass `speed=32, direction=(-1, 0)`.
        label = h.Text(font, time.strftime("%H:%M:%S"), position=(4, 4), color=(255, 255, 255))
        label.outline_color = (0, 0, 0, 255)
        label.outline_width = 0.15
        overlay = h.DrawList().text(label)

    # ------------------------------------------------------------------
    # STEP 3: Start autonomous OpenGL ES shader playback + live updates.
    # ------------------------------------------------------------------
    # `display.play_shader(...)` calls C `h75_runtime_play_shader_ex()`:
    #   - creates a headless EGL/GBM OpenGL ES context on the GPU thread
    #   - compiles `shader_path` (Shadertoy `mainImage`, `iTime`, `iResolution`,
    #     and auto-loads sidecar textures like `name.channel0`)
    #   - optionally runs a native-resolution GPU FXAA pass (`fxaa=True`)
    #   - composites `overlay` and submits frames to the BCM mapper at `cfg.fps`
    #
    # Alternate (add GPU bloom glow and adjust animation speed):
    #   display.play_shader(shader_path, fxaa=True, bloom=0.8,
    #                       bloom_threshold=0.65, time_scale=0.5, overlay=overlay)
    start = time.monotonic()
    try:
        with h.Display(cfg) as display:
            with display.play_shader(shader_path, fxaa=args.fxaa, overlay=overlay) as playback:
                # `playback.ready(10.0)` waits for EGL init + GLSL compilation in C.
                # If the shader has a syntax error or missing file, it raises right here.
                playback.ready(10.0)

                # While the GPU renders at 60+ FPS in C, Python only wakes up twice a
                # second to update the clock string.
                # Alternate (if you have no live updates, simply call `playback.wait()`).
                while duration <= 0 or (time.monotonic() - start) < duration:
                    if label is not None:
                        # Calls C `h75_text_string()` safely between frames — GPU never stalls.
                        # Alternate: `label.set_text(time.strftime("%H:%M:%S"))`
                        label.text = time.strftime("%H:%M:%S")
                    time.sleep(0.5)

            # Exiting `with display.play_shader(...)` calls `playback.stop()` cleanly.
            if args.snapshot:
                display.save_snapshot(args.snapshot)
            stats = display.stats()
            print(f"Done ({shader_path.name}): submitted={stats['submitted']} consumed={stats['consumed']}")
    except KeyboardInterrupt:
        pass


# ---------------------------------------------------------------------------
# IDEAS TO TRY NEXT:
#   1. Browse 70+ built-in shaders in the `shaders/` folder:
#        --shader shaders/cyber.glsl
#        --shader shaders/grafeq.glsl
#        --shader shaders/lava.glsl
#        --shader shaders/stars.glsl
#
#   2. Add a translucent dark badge behind the clock so it pops on bright shaders:
#        overlay = h.DrawList().rect(2, 2, cfg.width - 3, 20, (0, 0, 0, 140)).text(label)
#
#   3. Pause and resume the shader clock dynamically without stopping the display:
#        playback.pause()
#        time.sleep(2.0)
#        playback.resume()
#
#   4. Cycle through a list of shaders inside ONE `with h.Display(cfg)` block:
#        for path in ("shaders/cartoon.glsl", "shaders/cyber.glsl"):
#            with display.play_shader(path, fxaa=True) as pb:
#                pb.ready(10.0)
#                time.sleep(10.0)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
