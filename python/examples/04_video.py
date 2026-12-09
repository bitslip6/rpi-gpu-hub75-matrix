#!/usr/bin/env python3
"""Starter 04: Play a local video file with an optional CRT post-process shader.

WHEN TO USE THIS PATTERN:
  Use `display.play_video()` for looping clips, animations, or retro TV effects.
  FFmpeg decodes and scales frames in C (never blocking Python), and can feed
  each video frame into a GLSL post-process shader as `iChannel0`.

HOW TO RUN:
  # On a Raspberry Pi 5 panel (defaults to 64x64 --gpio; keep Python off CPU 3):
  taskset -c 0-2 python3 python/examples/04_video.py /path/to/clip.mp4 --preserve-aspect

  # Route the video through the built-in retro CRT TV shader + FXAA:
  taskset -c 0-2 python3 python/examples/04_video.py /path/to/clip.mp4 --crt --preserve-aspect

  # Without a panel (safe offscreen test):
  python3 python/examples/04_video.py /path/to/clip.mp4 --offscreen --crt --preserve-aspect
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

# `_common` only parses CLI flags so this file stays focused on `hub75gpu`.
# In your own script, simply write: `import hub75gpu as h`
from _common import base_parser, build_config, h, print_banner, resolve_asset, run_duration


def main() -> None:
    # ------------------------------------------------------------------
    # STEP 1: Parse CLI options, check FFmpeg support, and build `DisplayConfig`.
    # ------------------------------------------------------------------
    # Alternate (without CLI flags in your own app):
    #   cfg = h.DisplayConfig(
    #       width=64, height=64, fps=60, brightness=120,
    #       video_preserve_aspect=True,  # False stretches video to fill the matrix
    #       output_mode=h.OutputMode.WEIGHTED_BCM_PLANE_MAJOR,
    #   )
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("video", help="path to a local video file (.mp4, .mkv, .mov, .y4m, ...)")
    p.add_argument("--crt", action="store_true", help="apply shaders/retro_tv.glsl + FXAA")
    p.add_argument("--shader", default=None, help="custom GLSL post-process shader (samples iChannel0)")
    p.add_argument("--fxaa", action=argparse.BooleanOptionalAction, default=None,
                   help="GPU FXAA when using --crt/--shader (default: on with shader; --no-fxaa to disable)")
    p.add_argument("--preserve-aspect", action="store_true", help="letterbox/pillarbox instead of stretching")
    p.add_argument("--no-loop", action="store_true", help="stop at end of video instead of looping")
    args = p.parse_args()

    # FXAA runs as a GPU shader pass, so it only applies when a shader is active.
    if args.fxaa and not (args.shader or args.crt):
        p.error("--fxaa requires --crt or --shader")
    # `capabilities()["video"]` checks whether FFmpeg (libavcodec/libavformat/libswscale)
    # was compiled into the native library (`HUB75_BACKEND=gpu`).
    if not h.capabilities().get("video"):
        sys.exit("Video playback requires the GPU+FFmpeg build: HUB75_BACKEND=gpu pip install ./python")

    cfg = build_config(args, preserve_aspect=args.preserve_aspect)
    duration = run_duration(cfg, args)

    # Choose between two native C playback pipelines:
    #   - `shader_path is None`: pure FFmpeg decode + libswscale resize -> BCM mapper
    #     (calls C `h75_runtime_play_file()`, lowest GPU/memory overhead).
    #   - `shader_path` set: FFmpeg decodes frames and uploads each frame as `iChannel0`
    #     into an OpenGL ES GLSL shader at `cfg.fps` (calls C `h75_runtime_play_video_shader_ex()`).
    shader_path = resolve_asset(args.shader or "shaders/retro_tv.glsl") if (args.shader or args.crt) else None
    fxaa_enabled = (shader_path is not None) and (True if args.fxaa is None else args.fxaa)
    print_banner(cfg, args, show_fxaa=True, fxaa_on=fxaa_enabled)

    # ------------------------------------------------------------------
    # STEP 2: Open the display and play the video in a background C thread.
    # ------------------------------------------------------------------
    # `display.play_video(...)` spawns a C decoder thread (FFmpeg paces frames by
    # presentation timestamp / PTS). Python releases the GIL and uses ~0% CPU.
    #
    # Alternate (play with a live text overlay and half playback speed):
    #   display.play_video(args.video, loop=True, time_scale=0.5, overlay=my_drawlist)
    try:
        with h.Display(cfg) as display:
            with display.play_video(
                args.video,
                loop=not args.no_loop,
                shader=shader_path,
                fxaa=fxaa_enabled,
            ) as playback:
                # `playback.ready(10.0)` waits until FFmpeg opens the container/codec
                # (and compiles any post-process shader). Missing files or bad codecs
                # raise `OSError`/`ValueError` here rather than failing silently.
                playback.ready(10.0)

                # `playback.wait()` sleeps while releasing the GIL until either:
                #   - the video reaches EOF (when `loop=False`),
                #   - `timeout` expires (raising `TimeoutError` while looping), or
                #   - you press Ctrl+C (`KeyboardInterrupt`).
                # Alternate (if your app has other work to do, run your own loop
                # checking `playback.playing` instead of calling `playback.wait()`).
                if duration > 0:
                    try:
                        playback.wait(timeout=duration)
                    except TimeoutError:
                        pass  # Normal when looping for a fixed `--seconds` duration.
                else:
                    playback.wait()

            # Exiting `with display.play_video(...)` calls `playback.stop()` cleanly.
            if args.snapshot:
                display.save_snapshot(args.snapshot)
            stats = display.stats()
            print(f"Done ({Path(args.video).name}): submitted={stats['submitted']} consumed={stats['consumed']}")
    except KeyboardInterrupt:
        pass


# ---------------------------------------------------------------------------
# IDEAS TO TRY NEXT:
#   1. Composite a live SDF text title or clock on top of the video:
#        font = h.Font(resolve_asset("assets/roboto"), size=16)
#        title = h.Text(font, "NOW PLAYING", position=(4, 4), color=(255, 255, 255))
#        overlay = h.DrawList().text(title)
#        display.play_video(args.video, loop=True, overlay=overlay)
#
#   2. Play in slow motion or fast-forward (`time_scale` accepts 0.001..100):
#        display.play_video(args.video, loop=True, time_scale=0.5)
#
#   3. Add GPU bloom glow alongside `--crt`:
#        display.play_video(args.video, loop=True, shader=shader_path,
#                           fxaa=True, bloom=0.6, bloom_threshold=0.7)
#
#   4. Play a playlist of clips back-to-back inside ONE `with h.Display(cfg)`:
#        for clip in ("intro.mp4", "main.mp4", "outro.mp4"):
#            with display.play_video(clip, loop=False) as pb:
#                pb.ready(10.0)
#                pb.wait()   # Automatically advances when each clip hits EOF
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
