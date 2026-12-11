#!/usr/bin/env python3
"""Starter 02: Native 2D shapes (DrawList) + smooth scrolling SDF text.

WHEN TO USE THIS PATTERN:
  Use `DrawList` + `display.play()` for dashboards, clocks, status boards, and
  animated text. You describe what to draw ONCE in Python; the C renderer
  replays and animates it every frame at full display FPS with almost zero CPU.

HOW TO RUN:
  # On a Raspberry Pi 5 panel (defaults to 64x64 --gpio; keep Python off CPU 3):
  taskset -c 0-2 python3 python/examples/02_draw_and_text.py --text "STATUS: OK"

  # Without a panel (safe offscreen test + save a PNG snapshot):
  python3 python/examples/02_draw_and_text.py --offscreen --snapshot banner.png
"""
from __future__ import annotations

import time

# `_common` only parses CLI flags so this file stays focused on `hub75gpu`.
# In your own script, simply write: `import hub75gpu as h`
from _common import base_parser, build_config, h, print_banner, resolve_asset, run_duration


def main() -> None:
    # ------------------------------------------------------------------
    # STEP 1: Parse CLI options and create `DisplayConfig`.
    # ------------------------------------------------------------------
    # Alternate (without CLI flags in your own app):
    #   cfg = h.DisplayConfig(width=64, height=64, fps=60, brightness=120,
    #                         output_mode=h.OutputMode.WEIGHTED_BCM_PLANE_MAJOR)
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--font", default="assets/roboto", help="SDF font folder (metrics.csv + PNGs)")
    p.add_argument("--text", default="HELLO HUB75!", help="scrolling banner message")
    args = p.parse_args()

    cfg = build_config(args)
    print_banner(cfg, args)
    w, h_px = cfg.width, cfg.height
    duration = run_duration(cfg, args)

    # ------------------------------------------------------------------
    # STEP 2: Build a retained `DrawList` of native C 2D drawing commands.
    # ------------------------------------------------------------------
    # `h.DrawList()` allocates a C command list (`h75_resource` of kind DRAWLIST).
    # Each chained call appends one native command — replaying this list never
    # loops in Python. Commands execute in order (back-to-front, painter's order).
    # Colors accept `(R, G, B)` (opaque) or `(R, G, B, A)` (alpha-blended).
    #
    # Alternate (draw one frame imperatively without a DrawList):
    #   with display.frame() as frame:
    #       frame.clear((8, 12, 24)).rect(3, 3, w - 4, h_px - 4, (255, 255, 255, 28))
    scene = (
        h.DrawList()
        # Clears the frame buffer to a solid RGB(A) color in C.
        .clear((8, 12, 24))
        # Fills a polygon using normalized coordinates (0..1) with a smooth gradient.
        # Alternate: `.polygon(((0.1, 0.1), (0.9, 0.2), (0.5, 0.9)), (60, 120, 255))`
        .gradient(
            ((0, 0), (1, 0), (1, 1), (0, 1)),
            (10, 24, 64), (48, 12, 44),
            direction=h.GradientDirection.DIAGONAL,
            easing=h.Easing.OUT_QUAD,
        )
        # Inclusive integer pixel rectangle `(x0, y0, x1, y1, color)` with RGBA blending.
        .rect(3, 3, w - 4, h_px - 4, (255, 255, 255, 28))
        # Integer circle `(cx, cy, radius, color, filled=True|False)`.
        .circle(w // 4, h_px // 2, max(6, h_px // 4), (0, 180, 255, 110), filled=True)
        .circle(w - w // 4, h_px // 2, max(6, h_px // 4), (255, 120, 40, 200), filled=False)
        # Single lines (set `antialias=True` for Xiaolin Wu smooth edges).
        # Alternate (for hundreds/thousands of lines in one C copy):
        #   scene.lines_buffer(array("f", [x0, y0, x1, y1, ...]), (80, 255, 160))
        .line(4, 5, w - 5, 5, (80, 255, 160), antialias=True)
        .line(4, h_px - 6, w - 5, h_px - 6, (80, 255, 160), antialias=True)
    )

    # ------------------------------------------------------------------
    # STEP 3: Load an SDF font and attach a scrolling `Text` layer.
    # ------------------------------------------------------------------
    # `h.capabilities()` queries which optional C features were compiled in.
    # SDF text requires `libpng` (`capabilities()["text"] == True`).
    if h.capabilities().get("text"):
        # Calls C `h75_font_load()`: loads glyph PNGs + metrics.csv once and scales
        # them to `size` pixels tall.
        # Alternate (reuse one loaded font at multiple sizes without re-reading disk):
        #   base = h.Font(resolve_asset(args.font))
        #   small, big = base.scaled(14), base.scaled(28)
        font = h.Font(resolve_asset(args.font), size=max(14, h_px // 3))

        # Calls C `h75_text_new()`: creates a retained text object.
        # C caches the rasterized glyph bitmap and only re-rasterizes if text/style
        # changes; scrolling (`speed` in pixels per second along `direction`) just shifts the blit.
        # Set `speed=0` for static text.
        banner = h.Text(
            font, args.text,
            position=(w, h_px // 3),
            speed=36,
            direction=(-1, 0),       # (-1, 0) = right-to-left; (1, 0) = left-to-right
            color=(255, 245, 120),
        )
        # Property setters call C `h75_resource_set()` atomically at frame boundaries.
        banner.outline_color = (0, 0, 0, 255)  # Dark outline improves LED readability
        banner.outline_width = 0.12            # Normalized SDF thickness (0..1)
        banner.sine = (1.5, 3.0, 2.0)          # Vertical wave: (frequency, amplitude_px, speed)

        # Appends a C `H75_RENDER_TEXT` command; `scene` retains a native reference
        # to `banner` (and `banner` retains `font`), so C keeps them alive safely.
        scene.text(banner)

    # ------------------------------------------------------------------
    # STEP 4: Start the display and hand `scene` to the native C player.
    # ------------------------------------------------------------------
    # `display.play(scene)` calls C `h75_runtime_play()`: spawns a C producer thread
    # that replays `scene` at `cfg.fps` with an advancing clock (driving scrolling
    # text, sine waves, and 3D angular velocity) without ever invoking Python.
    #
    # Alternate 1 (Python-driven manual clock instead of autonomous C thread):
    #   with display.frame() as f:
    #       f.draw(scene, time=elapsed_seconds)
    #
    # Alternate 2 (nonblocking submit that drops frames if the queue is busy):
    #   accepted = display.try_submit(scene, time=elapsed_seconds)
    try:
        with h.Display(cfg) as display:
            with display.play(scene) as playback:
                # Waits for the native producer thread to initialize and report errors.
                playback.ready(2.0)
                if duration > 0:
                    time.sleep(duration)  # C animates while Python sleeps!
                else:
                    playback.wait()       # Blocks (interruptible by Ctrl+C) until stopped
            # Exiting `with display.play(...)` calls `playback.stop()`, leaving the
            # last rendered frame visible so `save_snapshot()` can capture it.
            if args.snapshot:
                display.save_snapshot(args.snapshot)
            stats = display.stats()
            print(f"Done: submitted={stats['submitted']} consumed={stats['consumed']}")
    except KeyboardInterrupt:
        pass


# ---------------------------------------------------------------------------
# IDEAS TO TRY NEXT:
#   1. Update the text LIVE while C keeps animating (replace `time.sleep`):
#        for i in range(10):
#            banner.text = f"COUNT: {i}"   # Alternate: `banner.set_text(...)`
#            time.sleep(1.0)
#
#   2. Rebuild the DrawList live without creating a new one:
#        scene.reset().clear((0, 0, 0)).circle(32, 32, 20, (0, 255, 120), filled=True)
#
#   3. Add a soft neon glow behind the text, or scroll vertically:
#        banner.glow_radius = 0.25
#        banner.glow_color = (255, 140, 20, 180)
#        # banner.orientation = h.TextOrientation.VERTICAL; banner.direction = (0, -1)
#
#   4. Composite a PNG sprite onto the same DrawList:
#        logo = h.Image.load("assets/nyan.png")
#        scene.blit(logo, x=4, y=4, dst_width=24, dst_height=24)
#
#   5. Add a spinning 3D cube rendered natively in C:
#        world = h.Scene3D(ambient=(0.25, 0.25, 0.25))
#        cube = h.Mesh.cube()
#        cube.set_color((80, 190, 255))
#        world.add(cube, angular_velocity=(0.5, 0.9, 0.2))
#        world.directional_light((-1, -1, -1), intensity=1.0)
#        scene.render(world, h.Camera(aspect=w / h_px))
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
