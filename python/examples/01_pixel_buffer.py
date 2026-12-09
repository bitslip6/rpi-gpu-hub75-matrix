#!/usr/bin/env python3
"""Starter 01: Draw pixels in Python and push frames to the LED matrix.

WHEN TO USE THIS PATTERN:
  Use `display.upload_frame(buf)` whenever your Python code already produces
  an image or pixel array (NumPy, Pillow/PIL, OpenCV, Matplotlib, cameras, etc.).
  Python writes the RGBA bytes; the C library handles RGB->BCM conversion and GPIO.

HOW TO RUN:
  # On a Raspberry Pi 5 panel (defaults to 64x64 --gpio; keep Python off CPU 3):
  taskset -c 0-2 python3 python/examples/01_pixel_buffer.py

  # Without a panel (safe offscreen test + save the final frame as a PNG):
  python3 python/examples/01_pixel_buffer.py --offscreen --snapshot plasma.png
"""
from __future__ import annotations

import math
import time

# `_common` only parses CLI flags so this file stays focused on `hub75gpu`.
# In your own script, simply write: `import hub75gpu as h`
from _common import base_parser, build_config, h, print_banner, run_duration

try:
    import numpy as np  # Optional: vectorizes pixel math in C (not required).
except ImportError:
    np = None


def main() -> None:
    # ------------------------------------------------------------------
    # STEP 1: Build a `DisplayConfig` describing your LED matrix.
    # ------------------------------------------------------------------
    # `build_config(args)` wraps CLI flags into an immutable `h.DisplayConfig`.
    # Nothing touches hardware yet — creating a config does zero allocation.
    #
    # Alternate (recommended in your own app without CLI flags):
    #   cfg = h.DisplayConfig(
    #       width=64, height=64, panel_width=64, panel_height=64,
    #       chains=1, ports=1, fps=60, brightness=120,
    #       output_mode=h.OutputMode.WEIGHTED_BCM_PLANE_MAJOR,
    #       offscreen=False,  # True to test without LED panels
    #   )
    #   cfg.validate()        # Optional: check settings before starting GPIO
    args = base_parser(__doc__.splitlines()[0]).parse_args()
    cfg = build_config(args)
    print_banner(cfg, args)

    w, h_px = cfg.width, cfg.height
    duration = run_duration(cfg, args)  # 0 = run until Ctrl+C (GPIO); 3s offscreen

    # ------------------------------------------------------------------
    # STEP 2: Pre-allocate ONE reusable RGBA pixel buffer.
    # ------------------------------------------------------------------
    # The C runtime expects top-down, tightly packed 8-bit pixels:
    #   pixel (x, y) lives at byte offset ((y * width + x) * 4) as [R, G, B, A].
    # Reusing one buffer avoids allocating/garbage-collecting memory every frame.
    #
    # Alternate 1 (zero-copy C-owned buffer):
    #   img = h.Image(w, h_px)
    #   with img.view() as mv:  # writable flat memoryview into C memory
    #       ...                 # (or `arr = img.numpy()` for an HxWx4 view)
    #
    # Alternate 2 (Pillow drawing instead of raw pixel arrays):
    #   from PIL import Image, ImageDraw
    #   pil_img = Image.new("RGBA", (w, h_px), (0, 0, 0, 255))
    #   ImageDraw.Draw(pil_img).ellipse((4, 4, w - 5, h_px - 5), outline=(0, 220, 255))
    #   display.upload_frame(pil_img.tobytes())
    if np is not None:
        buf = np.empty((h_px, w, 4), dtype=np.uint8)
        buf[:, :, 3] = 255  # Alpha channel = 255 (fully opaque)
        yy, xx = np.mgrid[0:h_px, 0:w].astype(np.float32)
        xx *= math.tau / max(w, 1)
        yy *= math.tau / max(h_px, 1)
    else:
        buf = bytearray(w * h_px * 4)
        buf[3::4] = b"\xff" * (w * h_px)  # Set every 4th byte (alpha) to 255
        # 256-entry sine lookup table (0..255) so pure Python stays fast.
        lut = [int(127.5 + 127.5 * math.sin(i * math.tau / 256)) for i in range(256)]

    # ------------------------------------------------------------------
    # STEP 3: Start the native display runtime and push frames.
    # ------------------------------------------------------------------
    # `with h.Display(cfg)` calls into C (`h75_runtime_create` + `h75_runtime_start`):
    #   - allocates the SPSC frame ring buffer
    #   - starts the C RGB->BCM encoder thread
    #   - starts the Pi 5 GPIO scanner thread (pinned to CPU 3) when offscreen=False
    # Exiting the `with` block calls `display.close()`, which joins worker threads
    # and blanks the LEDs even if you hit Ctrl+C or an exception occurs.
    #
    # Alternate (manual lifecycle without `with`):
    #   display = h.Display(cfg).start()
    #   try: ...
    #   finally: display.close()
    start = time.monotonic()
    frame_period = 1.0 / cfg.fps
    try:
        with h.Display(cfg) as display:
            next_tick = start
            while duration <= 0 or (time.monotonic() - start) < duration:
                t = time.monotonic() - start

                # Compute an animated RGB plasma wave into `buf`.
                if np is not None:
                    wave = np.sin(xx + t * 2.0) + np.sin(yy - t * 1.5)
                    buf[:, :, 0] = ((np.sin(wave) * 0.5 + 0.5) * 255).astype(np.uint8)
                    buf[:, :, 1] = ((np.sin(wave + 2.1) * 0.5 + 0.5) * 255).astype(np.uint8)
                    buf[:, :, 2] = ((np.sin(wave + 4.2) * 0.5 + 0.5) * 255).astype(np.uint8)
                else:
                    phase = int(t * 48)
                    i = 0
                    for y in range(h_px):
                        wy = lut[(y * 4 - phase) & 255]
                        for x in range(w):
                            v = (lut[(x * 4 + phase) & 255] + wy) >> 1
                            buf[i], buf[i + 1], buf[i + 2] = lut[v], lut[(v + 85) & 255], lut[(v + 170) & 255]
                            i += 4

                # Calls C `h75_runtime_upload_frame()`:
                #   acquires a ring slot -> copies `buf` directly via Python's buffer
                #   protocol (no temporary bytes copy) -> submits to the BCM mapper.
                # Releases the GIL while waiting up to `timeout` seconds for a free slot.
                #
                # Alternate 1 (3-channel RGB, e.g. OpenCV/camera frames):
                #   display.upload_frame(rgb_buf, format="RGB")
                #
                # Alternate 2 (upload pixels AND draw extra C shapes/text on top):
                #   with display.frame(timeout=1.0) as frame:
                #       frame.upload(buf)
                #       frame.rect(2, 2, 20, 10, (0, 0, 0, 160))
                display.upload_frame(buf, timeout=1.0)

                # Pace this Python loop to `cfg.fps` so animation speed stays steady.
                next_tick += frame_period
                sleep_for = next_tick - time.monotonic()
                if sleep_for > 0:
                    time.sleep(sleep_for)

            # `save_snapshot()` flushes pending frames in C and encodes a PNG via libpng.
            # Alternate (inspect raw RGBA bytes in Python without writing a file):
            #   rgba_bytes = display.snapshot()
            if args.snapshot:
                display.save_snapshot(args.snapshot)

            # `stats()` reads atomic counters from C (submitted, consumed, mapped, scanned, dropped).
            stats = display.stats()
            print(f"Done ({'numpy' if np is not None else 'bytearray'}): "
                  f"submitted={stats['submitted']} consumed={stats['consumed']}")
    except KeyboardInterrupt:
        pass


# ---------------------------------------------------------------------------
# IDEAS TO TRY NEXT:
#   1. Load and scale a PNG/JPEG file using the built-in native image loader:
#        sprite = h.Image.load("assets/nyan.png")
#        with display.frame() as frame:
#            frame.clear((0, 0, 0)).blit(sprite, x=0, y=0, dst_width=w, dst_height=h_px)
#
#   2. Pass `row_stride=` if your source buffer has padded rows (e.g. stride > w*4):
#        display.upload_frame(padded_buf, row_stride=padded_pitch)
#
#   3. Want shapes + smooth scrolling text with ZERO per-pixel Python loop?
#        See 02_draw_and_text.py next!
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
