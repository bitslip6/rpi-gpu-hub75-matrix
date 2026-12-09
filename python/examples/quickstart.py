#!/usr/bin/env python3
"""Guided Python onboarding launcher for hub75gpu starter examples.

Prints compiled capabilities, summarizes the four starter patterns, and lets
you run any example directly (starters default to -W 64 -H 64 --gpio).

Run:
    python3 python/examples/quickstart.py              # interactive menu (or list if non-TTY)
    python3 python/examples/quickstart.py --list       # print starter overview and commands
    taskset -c 0-2 python3 python/examples/quickstart.py --run 1
    python3 python/examples/quickstart.py --run 2 -- --offscreen --snapshot out.png
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

try:
    import hub75gpu as h
except ModuleNotFoundError:
    _pkg = Path(__file__).resolve().parents[1]
    if list((_pkg / "hub75gpu").glob("_native*.so")):
        sys.path.insert(0, str(_pkg))
        import hub75gpu as h
    else:
        raise SystemExit("hub75gpu not found. Activate your venv (`source .venv/bin/activate`) or install with `pip install ./python`.")

EXAMPLES_DIR = Path(__file__).resolve().parent

STARTERS = (
    ("1", "01_pixel_buffer.py", "Python RGBA buffer (bytearray / NumPy / Pillow) -> upload_frame()"),
    ("2", "02_draw_and_text.py", "Native 2D DrawList primitives + animated SDF scrolling text"),
    ("3", "03_shader.py", "GPU GLSL shader (FXAA) + live-updating text overlay"),
    ("4", "04_video.py", "FFmpeg video loop + optional CRT post-process shader (needs video path)"),
)


def print_overview() -> None:
    caps = h.capabilities()
    features = [k for k in ("cpu", "shader", "video", "text", "png", "neon") if caps.get(k)]
    print(f"hub75gpu {h.__version__} (backend={caps['backend']}, ABI={caps['abi']})")
    print(f"Compiled features: {', '.join(features)}")
    print("\nStarter templates (default: -W 64 -H 64 --gpio; pass --offscreen to run without panels):")
    for num, script, desc in STARTERS:
        print(f"  [{num}] {script:<20} {desc}")
    print("\nCommon hardware & output options supported by every starter:")
    print("  -W/--width (64)  -H/--height (64)  --panel-width  --panel-height  -c/--chains  -p/--ports")
    print("  -f/--fps (60)    -b/--brightness (120)  --pwm-bits (11)  --pio-oe")
    print("  --output-mode (plane-major|row-major|equal-slot)  --panel-order (rgb|...)  --mapping")
    print("  --fxaa/--no-fxaa (shaders/video-shader)  --gpio (default)  |  --offscreen  (--help)")
    print("\nRun an example on Pi 5 panels (launch off isolated CPU 3):")
    print("  taskset -c 0-2 python3 python/examples/01_pixel_buffer.py")
    print("  taskset -c 0-2 python3 python/examples/02_draw_and_text.py")
    print("  taskset -c 0-2 python3 python/examples/03_shader.py --shader shaders/cartoon.glsl")
    print("  taskset -c 0-2 python3 python/examples/04_video.py /path/to/clip.mp4 --crt --preserve-aspect")
    print("\nRun without panels (offscreen on any Linux host):")
    print("  python3 python/examples/02_draw_and_text.py --offscreen --snapshot out.png")
    print("\nFor the full production CLI (all flags, dashboard, doctor):")
    print("  python3 -m hub75gpu --doctor")
    print("  python3 -m hub75gpu --help")


def run_starter(choice: str, extra: list[str]) -> int:
    mapping = {num: script for num, script, _ in STARTERS}
    script = mapping.get(choice)
    if script is None:
        print(f"Unknown starter '{choice}'. Choose 1, 2, 3, or 4.", file=sys.stderr)
        return 2
    cmd = [sys.executable, str(EXAMPLES_DIR / script), *extra]
    print("+", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Interactive quickstart for hub75gpu Python examples.")
    p.add_argument("--list", action="store_true", help="print starter overview and exit")
    p.add_argument("--run", choices=("1", "2", "3", "4"), help="run starter 1..4 immediately")
    p.add_argument("extra", nargs=argparse.REMAINDER, help="extra arguments forwarded after '--'")
    args = p.parse_args(argv)
    extra = args.extra[1:] if args.extra and args.extra[0] == "--" else args.extra

    if args.run:
        return run_starter(args.run, extra)

    print_overview()
    if args.list or not sys.stdin.isatty():
        return 0

    try:
        choice = input("\nRun a starter now [1-3, or 4 <video_path>, Enter to quit]: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return 0
    if not choice:
        return 0
    parts = choice.split()
    return run_starter(parts[0], parts[1:] + extra)


if __name__ == "__main__":
    raise SystemExit(main())
