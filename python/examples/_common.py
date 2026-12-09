"""Shared CLI & DisplayConfig helper for the Python starter examples.

You do NOT need this helper in your own app — it only keeps repetitive
command-line flag parsing out of the starter scripts so you can focus on the
hub75gpu API itself. In your own program, construct ``hub75gpu.DisplayConfig``
directly, for example:

    import hub75gpu as h
    cfg = h.DisplayConfig(
        width=64, height=64, fps=60, brightness=120,
        output_mode=h.OutputMode.WEIGHTED_BCM_PLANE_MAJOR,
    )
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

try:
    import hub75gpu as h
except ModuleNotFoundError:
    # Allow running directly from an in-place repo checkout without PYTHONPATH=python.
    _pkg = Path(__file__).resolve().parents[1]
    if list((_pkg / "hub75gpu").glob("_native*.so")):
        sys.path.insert(0, str(_pkg))
        import hub75gpu as h
    else:
        raise SystemExit(
            "hub75gpu not found. Activate your venv (`source .venv/bin/activate`) "
            "or install with `pip install ./python`."
        )

REPO_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_MODES = {
    "plane-major": h.OutputMode.WEIGHTED_BCM_PLANE_MAJOR,
    "row-major": h.OutputMode.WEIGHTED_BCM,
    "equal-slot": h.OutputMode.EQUAL_SLOT,
}
PANEL_ORDERS = {m.name.lower(): m for m in h.PanelOrder}
MAPPINGS = {
    "none": h.Mapping.NONE,
    "flip": h.Mapping.FLIP,
    "mirror": h.Mapping.MIRROR,
    "mirror-flip": h.Mapping.MIRROR_FLIP,
}


def resolve_asset(path: str) -> Path:
    """Find a shader or font directory from the current folder or repo root."""
    p = Path(path)
    return p if p.exists() else REPO_ROOT / path


def base_parser(description: str) -> argparse.ArgumentParser:
    """Create an argument parser with the common HUB75 hardware/output flags."""
    p = argparse.ArgumentParser(description=description)
    hw = p.add_argument_group("hardware & output options")
    hw.add_argument("-W", "--width", type=int, default=64, help="total display width in pixels (default: 64)")
    hw.add_argument("-H", "--height", type=int, default=64, help="total display height in pixels (default: 64)")
    hw.add_argument("--panel-width", type=int, default=None, help="single panel width (default: inferred, 64)")
    hw.add_argument("--panel-height", type=int, default=None, help="single panel height (default: inferred, 64/32)")
    hw.add_argument("-c", "--chains", type=int, default=None, help="chained panels per port (default: width/panel-width)")
    hw.add_argument("-p", "--ports", type=int, default=None, help="parallel HUB75 ports 1..3 (default: height/panel-height)")
    hw.add_argument("-f", "--fps", type=int, default=60, help="target frame rate 1..200 (default: 60)")
    hw.add_argument("-b", "--brightness", type=int, default=120, help="LED brightness 0..254 (default: 120)")
    hw.add_argument("--pwm-bits", type=int, default=11, help="weighted BCM bit planes 1..11 (default: 11)")
    hw.add_argument("--pio-oe", action="store_true", help="enable Pi 5 RP1 PIO hardware-timed OE pulses")
    hw.add_argument("--output-mode", choices=tuple(OUTPUT_MODES), default="plane-major", help="BCM scan mode (default: plane-major)")
    hw.add_argument("--panel-order", choices=tuple(PANEL_ORDERS), default="rgb", help="RGB channel wiring order (default: rgb)")
    hw.add_argument("--mapping", choices=tuple(MAPPINGS), default="none", help="panel flip/mirror transform (default: none)")
    mode = hw.add_mutually_exclusive_group()
    mode.add_argument("--gpio", action="store_true", help="drive physical panels (default; Pi 5: run with taskset -c 0-2)")
    mode.add_argument("--offscreen", action="store_true", help="render without GPIO")
    p.add_argument("--seconds", type=float, default=None, help="duration (default: Ctrl+C on GPIO, 3s offscreen)")
    p.add_argument("--snapshot", help="optional PNG path to save the final frame")
    return p


def build_config(args: argparse.Namespace, *, preserve_aspect: bool = False) -> h.DisplayConfig:
    """Turn parsed CLI flags into a DisplayConfig (auto-inferring panel grid)."""
    panel_w = args.panel_width or (64 if args.width >= 64 and args.width % 64 == 0 else args.width)
    panel_h = args.panel_height or (64 if args.height % 64 == 0 else (32 if args.height % 32 == 0 else args.height))
    return h.DisplayConfig(
        width=args.width,
        height=args.height,
        panel_width=panel_w,
        panel_height=panel_h,
        chains=args.chains or max(1, args.width // panel_w),
        ports=args.ports or max(1, args.height // panel_h),
        output_mode=OUTPUT_MODES[args.output_mode],
        panel_order=PANEL_ORDERS[args.panel_order],
        mapping=MAPPINGS[args.mapping],
        pwm_bits=args.pwm_bits,
        pio_oe=args.pio_oe,
        video_preserve_aspect=preserve_aspect,
        fps=args.fps,
        brightness=args.brightness,
        offscreen=args.offscreen,
    )


def run_duration(cfg: h.DisplayConfig, args: argparse.Namespace) -> float:
    """Default to 3 seconds offscreen, or run until Ctrl+C (0.0) on GPIO."""
    return (3.0 if cfg.offscreen else 0.0) if args.seconds is None else args.seconds


def print_banner(cfg: h.DisplayConfig, args: argparse.Namespace, *, show_fxaa: bool = False, fxaa_on: bool = False) -> None:
    """Print the active display settings and common CLI flags at startup."""
    target = "offscreen" if cfg.offscreen else "gpio"
    pio = " | pio-oe" if cfg.pio_oe else ""
    fxaa = " | fxaa" if fxaa_on else ""
    fxaa_hint = "--fxaa/--no-fxaa " if show_fxaa else ""
    print(f"Display: {cfg.width}x{cfg.height} ({cfg.chains}x{cfg.ports} panels of "
          f"{cfg.panel_width}x{cfg.panel_height}) | {target} | {cfg.fps} FPS | "
          f"brightness={cfg.brightness}/254 | {args.output_mode} {cfg.pwm_bits}b{pio}{fxaa} | {args.panel_order}")
    print("Common options: -W/--width -H/--height --panel-width --panel-height -c/--chains -p/--ports\n"
          f"                -f/--fps -b/--brightness --pwm-bits --pio-oe {fxaa_hint}--output-mode\n"
          "                --panel-order --mapping --gpio (default) | --offscreen  (--help for all)",
          flush=True)
