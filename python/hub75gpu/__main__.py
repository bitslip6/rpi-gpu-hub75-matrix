"""HUB75 runtime CLI: python -m hub75gpu --help.

Mirrors example_runtime: physical Pi 5 GPIO output is the default; pass
--offscreen to render without opening GPIO.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import fcntl
import math
import os
from pathlib import Path
import platform
import resource
import selectors
import struct
import sys
import termios
import time
from typing import Any, Mapping, TextIO

import hub75gpu as h

_SHADER_EXTENSIONS = frozenset({".glsl", ".frag", ".fs"})
_VIDEO_EXTENSIONS = frozenset({
    ".mp4", ".m4v", ".mkv", ".webm", ".mov", ".avi", ".mpg", ".mpeg", ".ts", ".y4m",
})
_DASHBOARD_REFRESH_NS = 500_000_000
_CPU_WINDOW_SAMPLES = 4
_MAX_TEXT_BYTES = 65535

_STYLE_NORMAL = 0
_STYLE_TITLE = 1
_STYLE_GOOD = 2
_STYLE_ACCENT = 3
_STYLE_MUTED = 4
_STYLE_WARNING = 5
_STYLE_ERROR = 6

_STYLE_SGR = (
    "\033[0;37m",
    "\033[0;1;36m",
    "\033[0;1;32m",
    "\033[0;36m",
    "\033[0;2m",
    "\033[0;1;33m",
    "\033[0;1;31m",
)

_VALUE_OPTIONS = frozenset({
    "--demo", "-W", "--width", "-H", "--height", "-p", "--ports", "-c", "--chains",
    "--panel-width", "--panel-height", "-f", "--fps", "--bit-depth", "--queue-depth",
    "--output-mode", "--pwm-bits", "--pwm-lsb-ns", "--frame-pause-us",
    "--color-curve", "--gamma", "-b", "--brightness", "-d", "--dither",
    "--tone-mapping", "--tone-level", "--panel-order", "--mapping",
    "--seconds", "-n", "--frames", "--warmup", "--lines", "-s", "--speed",
    "--bloom", "--bloom-threshold",
    "-i", "--file", "--video-shader", "-o", "--dump-rgba",
    "-t", "--text", "--font", "--text-size", "--text-y", "--text-position",
    "--text-direction", "--text-speed", "--text-style", "--text-sine",
    "--text-color", "--text-outline-color", "--text-outline-width",
    "--text-weight", "--text-tracking",
})

_OUTPUT_MODE_MAP = {
    "plane-major": h.OutputMode.WEIGHTED_BCM_PLANE_MAJOR,
    "row-major": h.OutputMode.WEIGHTED_BCM,
    "equal-slot": h.OutputMode.EQUAL_SLOT,
}

_TONE_MAPPING_MAP = {
    "none": h.ToneMapping.NONE,
    "aces": h.ToneMapping.ACES,
    "reinhard": h.ToneMapping.REINHARD,
    "hable": h.ToneMapping.HABLE,
    "saturation": h.ToneMapping.SATURATION,
    "sigmoid": h.ToneMapping.SIGMOID,
}

_PANEL_ORDER_MAP = {
    "rgb": h.PanelOrder.RGB,
    "rbg": h.PanelOrder.RBG,
    "grb": h.PanelOrder.GRB,
    "gbr": h.PanelOrder.GBR,
    "brg": h.PanelOrder.BRG,
    "bgr": h.PanelOrder.BGR,
}

_MAPPING_MAP = {
    "none": h.Mapping.NONE,
    "flip": h.Mapping.FLIP,
    "mirror": h.Mapping.MIRROR,
    "mirror-flip": h.Mapping.MIRROR_FLIP,
    "u": h.Mapping.U,
}


@dataclass
class _TextOptions:
    enabled: bool = False
    stdin_text: bool = False
    message: str = "NATIVE HUB75"
    font: str = "assets/roboto"
    size: float = 16.0
    position: list[float] = field(default_factory=lambda: [2.0, 2.0])
    direction: list[float] = field(default_factory=lambda: [-1.0, 0.0])
    speed: float = 20.0
    weight: float = 1.0
    tracking: float = 0.0
    color: tuple[int, int, int, int] = (255, 255, 255, 255)
    outline_color: tuple[int, int, int, int] = (0, 0, 0, 255)
    outline_width: float = 0.1
    sine: tuple[float, float, float] = (0.0, 0.0, 0.0)
    wrap: bool = True


def _normalize_argv(argv: list[str]) -> list[str]:
    """Attach negative or colon-separated negative values to known value options.

    Standard argparse treats tokens like ``-1:0`` as flags rather than values.
    Tokens starting with ``--`` are never attached so missing-value errors work.
    """
    out: list[str] = []
    i = 0
    n = len(argv)
    while i < n:
        tok = argv[i]
        if tok in _VALUE_OPTIONS and i + 1 < n:
            nxt = argv[i + 1]
            if nxt.startswith("-") and not nxt.startswith("--"):
                if tok.startswith("--"):
                    out.append(f"{tok}={nxt}")
                else:
                    out.append(f"{tok}{nxt}")
                i += 2
                continue
        out.append(tok)
        i += 1
    return out


def _parse_numbers(value: str, count: int, low: float, high: float) -> list[float] | None:
    parts = value.split(":")
    if len(parts) != count:
        return None
    result: list[float] = []
    for part in parts:
        if not part or part.strip() != part:
            return None
        try:
            v = float(part)
        except ValueError:
            return None
        if not math.isfinite(v) or v < low or v > high:
            return None
        result.append(v)
    return result


def _parse_hex_color(value: str) -> tuple[int, int, int, int] | None:
    if value.startswith("#"):
        value = value[1:]
    if len(value) not in (6, 8):
        return None
    if any(ch not in "0123456789abcdefABCDEF" for ch in value):
        return None
    rgba = int(value, 16)
    if len(value) == 6:
        rgba = (rgba << 8) | 0xFF
    return ((rgba >> 24) & 0xFF, (rgba >> 16) & 0xFF, (rgba >> 8) & 0xFF, rgba & 0xFF)


def _set_font(opts: _TextOptions, value: str, *, bare_under_assets: bool) -> bool:
    if not value or len(value.encode("utf-8")) >= 1024:
        return False
    prefix = "assets/" if (bare_under_assets and "/" not in value) else ""
    full = prefix + value
    if len(full.encode("utf-8")) >= 1024:
        return False
    opts.font = full
    return True


def _apply_text_style(opts: _TextOptions, value: str) -> bool:
    if len(value.encode("utf-8")) >= 1200:
        return False
    fields = value.split(":")
    if len(fields) > 5:
        return False
    for idx, item in enumerate(fields):
        if not item:
            continue
        if idx == 0:
            if not _set_font(opts, item, bare_under_assets=True):
                return False
        elif idx == 1:
            nums = _parse_numbers(item, 1, 0.001, 4.0)
            if nums is None:
                return False
            opts.weight = nums[0]
        elif idx == 2:
            col = _parse_hex_color(item)
            if col is None:
                return False
            opts.color = col
        elif idx == 3:
            col = _parse_hex_color(item)
            if col is None:
                return False
            opts.outline_color = col
        elif idx == 4:
            nums = _parse_numbers(item, 1, 0.0, 1.0)
            if nums is None:
                return False
            opts.outline_width = nums[0]
    return True


def _classify_file(raw_path: str) -> str | None:
    """Inspect only the final path component, matching runtime_demo_file_type."""
    name = raw_path.rsplit("/", 1)[-1]
    dot = name.rfind(".")
    if dot < 0:
        return None
    ext = name[dot:].lower()
    if ext in _SHADER_EXTENSIONS:
        return "shader"
    if ext in _VIDEO_EXTENSIONS:
        return "video"
    return None


def _parse_strict_int(value: str) -> int | None:
    if not value or value.strip() != value:
        return None
    try:
        return int(value, 10)
    except ValueError:
        return None


def _parse_finite_float(value: str) -> float | None:
    if not value or value.strip() != value:
        return None
    try:
        v = float(value)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


class _TextOptionAction(argparse.Action):
    """Apply text flags in command-line order onto namespace.text_options."""

    def __init__(self, option_strings: list[str], dest: str, *, kind: str, **kwargs: Any):
        self._kind = kind
        super().__init__(option_strings, dest, **kwargs)

    def __call__(self, parser: argparse.ArgumentParser, namespace: argparse.Namespace,
                 values: Any, option_string: str | None = None) -> None:
        opts: _TextOptions = namespace.text_options
        opt = option_string or self.option_strings[0]
        if self._kind == "no_wrap":
            opts.enabled = True
            opts.wrap = False
            return
        assert isinstance(values, str)
        valid = False
        if self._kind == "font":
            valid = _set_font(opts, values, bare_under_assets=False)
        elif self._kind == "message":
            valid = len(values.encode("utf-8")) <= _MAX_TEXT_BYTES
            if valid:
                opts.stdin_text = values == "-"
                opts.message = "" if opts.stdin_text else values
        elif self._kind == "size":
            nums = _parse_numbers(values, 1, 0.001, 256.0)
            if nums is not None:
                opts.size = nums[0]
                valid = True
        elif self._kind == "y":
            nums = _parse_numbers(values, 1, -65535.0, 65535.0)
            if nums is not None:
                opts.position[1] = nums[0]
                valid = True
        elif self._kind == "position":
            nums = _parse_numbers(values, 2, -65535.0, 65535.0)
            if nums is not None:
                opts.position = nums
                valid = True
        elif self._kind == "direction":
            nums = _parse_numbers(values, 2, -1.0, 1.0)
            if nums is not None:
                opts.direction = nums
                valid = True
        elif self._kind == "speed":
            nums = _parse_numbers(values, 1, -65535.0, 65535.0)
            if nums is not None:
                opts.speed = nums[0]
                valid = True
        elif self._kind == "style":
            valid = _apply_text_style(opts, values)
        elif self._kind == "sine":
            nums = _parse_numbers(values, 3, -4096.0, 4096.0)
            if nums is not None and -100.0 <= nums[0] <= 100.0:
                opts.sine = (nums[0], nums[1], nums[2])
                valid = True
        elif self._kind == "color":
            col = _parse_hex_color(values)
            if col is not None:
                opts.color = col
                valid = True
        elif self._kind == "outline_color":
            col = _parse_hex_color(values)
            if col is not None:
                opts.outline_color = col
                valid = True
        elif self._kind == "outline_width":
            nums = _parse_numbers(values, 1, 0.0, 1.0)
            if nums is not None:
                opts.outline_width = nums[0]
                valid = True
        elif self._kind == "weight":
            nums = _parse_numbers(values, 1, 0.001, 4.0)
            if nums is not None:
                opts.weight = nums[0]
                valid = True
        elif self._kind == "tracking":
            nums = _parse_numbers(values, 1, -256.0, 256.0)
            if nums is not None:
                opts.tracking = nums[0]
                valid = True
        if not valid:
            parser.error(f"invalid value {values!r} for {opt}")
        opts.enabled = True


class _StdinTextReader:
    """Nonblocking blank-line-delimited stdin record reader using selectors."""

    def __init__(self, fd: int) -> None:
        self._fd = fd
        self._selector: selectors.BaseSelector | None = selectors.DefaultSelector()
        self._selector.register(fd, selectors.EVENT_READ)
        self._record = bytearray()
        self._eof = False
        self._line_empty = True

    def close(self) -> None:
        if self._selector is not None:
            try:
                self._selector.unregister(self._fd)
            except Exception:
                pass
            self._selector.close()
            self._selector = None

    def poll(self, text_res: h.Text) -> None:
        if self._eof or self._selector is None:
            return
        for _ in range(64):
            if self._eof:
                return
            try:
                events = self._selector.select(timeout=0)
            except InterruptedError:
                return
            except OSError as exc:
                raise OSError("reading stdin text failed") from exc
            if not events:
                return
            try:
                data = os.read(self._fd, 4096)
            except (BlockingIOError, InterruptedError):
                return
            except OSError as exc:
                raise OSError("reading stdin text failed") from exc
            self._eof = len(data) == 0
            total = len(data)
            limit = total + (1 if self._eof else 0)
            for idx in range(limit):
                is_eof = idx == total
                ch = 0x0A if is_eof else data[idx]
                if ch == 0x0D:
                    continue
                if (ch == 0x0A and self._line_empty) or is_eof:
                    if self._record:
                        try:
                            decoded = self._record.decode("utf-8")
                        except UnicodeDecodeError as exc:
                            raise ValueError(
                                "stdin text record exceeds 65535 bytes or contains NUL"
                            ) from exc
                        text_res.text = decoded
                        self._record.clear()
                else:
                    if len(self._record) == _MAX_TEXT_BYTES or ch == 0:
                        raise ValueError("stdin text record exceeds 65535 bytes or contains NUL")
                    self._record.append(0x20 if ch == 0x0A else ch)
                self._line_empty = ch == 0x0A


class _CpuWindow:
    """Four-sample time-weighted rolling CPU average matching runtime_dashboard_metrics.h."""

    def __init__(self) -> None:
        self._cpu: list[int] = [0] * _CPU_WINDOW_SAMPLES
        self._wall: list[int] = [0] * _CPU_WINDOW_SAMPLES
        self._next = 0
        self._count = 0

    def average(self, cpu_ns: int, wall_ns: int) -> float:
        if wall_ns > 0:
            self._cpu[self._next] = cpu_ns
            self._wall[self._next] = wall_ns
            self._next = (self._next + 1) % _CPU_WINDOW_SAMPLES
            if self._count < _CPU_WINDOW_SAMPLES:
                self._count += 1
        total_cpu = sum(self._cpu[:self._count])
        total_wall = sum(self._wall[:self._count])
        return (100.0 * total_cpu / total_wall) if total_wall else 0.0


def _read_rss_mib() -> str:
    try:
        parts = Path("/proc/self/statm").read_text().split()
        resident_pages = int(parts[1])
        page_size = os.sysconf("SC_PAGESIZE")
        if page_size > 0:
            mib = resident_pages * page_size / 1048576.0
            return f"{mib:.1f} MiB"
    except Exception:
        pass
    return "n/a"


def _sanitize_line(text: str) -> str:
    return "".join("?" if (ord(c) < 32 or ord(c) == 127) else c for c in text)


def _terminal_size(stream: TextIO) -> tuple[int, int]:
    try:
        raw = fcntl.ioctl(stream.fileno(), termios.TIOCGWINSZ, b"\x00" * 8)
        rows, cols = struct.unpack("HH", raw[:4])
        if cols > 0 and rows > 0:
            return cols, rows
    except Exception:
        pass
    return 80, 24


class _Dashboard:
    """Live 500 ms stderr status dashboard matching examples/runtime_demo.h."""

    def __init__(self, enabled: bool, stream: TextIO = sys.stderr) -> None:
        self.enabled = enabled
        self._stream = stream
        self.terminal = False
        self.color = False
        self.columns = 80
        self.rows = 24
        self._row = 0
        self._started = 0
        self._previous_ns = 0
        self._previous_cpu = 0
        self._previous: Mapping[str, Any] | None = None
        self._cpu_window = _CpuWindow()

    def begin(self, display: h.Display) -> None:
        if not self.enabled:
            return
        term = os.environ.get("TERM")
        try:
            is_tty = self._stream.isatty()
        except Exception:
            is_tty = False
        self.terminal = bool(is_tty and term and term != "dumb")
        no_color = os.environ.get("NO_COLOR")
        self.color = self.terminal and not bool(no_color)
        self._started = self._previous_ns = time.monotonic_ns()
        self._previous_cpu = time.process_time_ns()
        self._previous = display.stats()
        if self.terminal:
            self.columns, self.rows = _terminal_size(self._stream)
            self._row = 0
            self._stream.write("\033[?1049h\033[?25l\033[2J\033[H")
            self._line(_STYLE_TITLE, "HUB75 / LIVE RUNTIME")
            self._line(_STYLE_MUTED, "Collecting first 0.5 s sample...")
            self._stream.flush()

    def _render(self, style: int, line: str, spans: list[tuple[int, int]]) -> None:
        line = _sanitize_line(line)
        if not self.terminal:
            self._stream.write(line + "\n")
            return
        self._row += 1
        if self._row >= self.rows:
            return
        visible = min(len(line), max(0, self.columns - 1))
        out = ["\033[2K"]
        if self.color:
            out.append(_STYLE_SGR[style])
        offset = 0
        for start, length in spans:
            if start >= visible:
                break
            out.append(line[offset:start])
            clamped = min(length, visible - start)
            if self.color:
                out.append("\033[0;94m")
            out.append(line[start:start + clamped])
            if self.color:
                out.append(_STYLE_SGR[style])
            offset = start + clamped
        out.append(line[offset:visible])
        if self.color:
            out.append("\033[0m")
        out.append("\n")
        self._stream.write("".join(out))

    def _line(self, style: int, text: str) -> None:
        self._render(style, text, [])

    def _fields(self, style: int, template: str, *values: str) -> None:
        parts = template.split("{}")
        spans: list[tuple[int, int]] = []
        chunks: list[str] = []
        length = 0
        for idx, chunk in enumerate(parts):
            chunks.append(chunk)
            length += len(chunk)
            if idx < len(values):
                val = values[idx]
                spans.append((length, len(val)))
                chunks.append(val)
                length += len(val)
        self._render(style, "".join(chunks), spans)

    def update(self, display: h.Display, config: h.DisplayConfig, source: str,
               speed: float, *, force: bool = False) -> None:
        if not self.enabled or self._previous is None:
            return
        now = time.monotonic_ns()
        interval = now - self._previous_ns
        if not force and interval < _DASHBOARD_REFRESH_NS:
            return
        if interval <= 0:
            return
        stats = display.stats()
        cpu = time.process_time_ns()
        prev = self._previous
        submitted = stats["submitted"] - prev["submitted"]
        consumed = stats["consumed"] - prev["consumed"]
        mapped = stats["mapped"] - prev["mapped"]
        scanned = stats["scanned"] - prev["scanned"]
        hz = 1e9 / interval
        cpu_percent = self._cpu_window.average(cpu - self._previous_cpu, interval)
        latency = ((stats["latency_total_ns"] - prev["latency_total_ns"]) / consumed / 1e6
                   if consumed else 0.0)
        render = ((stats["render_ns"] - prev["render_ns"]) / submitted / 1e6
                  if submitted else 0.0)
        wait = ((stats["queue_wait_ns"] - prev["queue_wait_ns"]) / submitted / 1e6
                if submitted else 0.0)
        map_ms = ((stats["map_ns"] - prev["map_ns"]) / mapped / 1e6
                  if mapped else 0.0)
        copy_ms = ((stats["copy_ns"] - prev["copy_ns"]) / consumed / 1e6
                   if consumed else 0.0)
        memory = _read_rss_mib()
        uptime = (now - self._started) // 1_000_000_000
        state_val = stats["state"]
        state_name = "PAUSED" if stats["paused"] else (
            state_val.name if isinstance(state_val, h.DisplayState)
            else h.DisplayState(state_val).name
        )
        if self.terminal:
            self.columns, self.rows = _terminal_size(self._stream)
            self._row = 0
            self._stream.write("\033[H")
        self._line(_STYLE_TITLE,
                   "HUB75  /  LIVE RUNTIME                              Ctrl+C to stop")
        state_style = (_STYLE_WARNING if stats["paused"] else
                       _STYLE_GOOD if state_val == h.DisplayState.RUNNING else _STYLE_MUTED)
        self._fields(
            state_style,
            "{}  |  up {}  |  UI {} ms / sample {} s",
            state_name,
            f"{uptime // 3600:02d}:{uptime // 60 % 60:02d}:{uptime % 60:02d}",
            str(_DASHBOARD_REFRESH_NS // 1_000_000),
            f"{interval / 1e9:.2f}",
        )
        self._fields(
            _STYLE_MUTED,
            "Canvas {}  |  panels {}  |  {} chains x {} ports",
            f"{config.width}x{config.height}",
            f"{config.panel_width}x{config.panel_height}",
            str(config.chains),
            str(config.ports),
        )
        weighted = config.output_mode in (
            h.OutputMode.WEIGHTED_BCM, h.OutputMode.WEIGHTED_BCM_PLANE_MAJOR,
        )
        mode_str = (
            "weighted-bcm (plane-major)"
            if config.output_mode == h.OutputMode.WEIGHTED_BCM_PLANE_MAJOR
            else "weighted-bcm (row-major)" if weighted else "equal-slot"
        )
        curve_str = "CIE" if config.color_curve == h.ColorCurve.CIE else "gamma"
        out_str = f"{'offscreen' if config.offscreen else 'GPIO':<9s}"
        mode_pad = f"{mode_str:<12s}"
        if weighted:
            active_bits = stats["active_pwm_bits"] or config.pwm_bits
            self._fields(
                _STYLE_MUTED,
                "Output {} |  {} |  curve {}  |  {} bits (active bits {}/{})",
                out_str, mode_pad, curve_str,
                str(config.pwm_bits), str(active_bits), str(config.pwm_bits),
            )
        else:
            self._fields(
                _STYLE_MUTED,
                "Output {} |  {} |  curve {}  |  {} bits",
                out_str, mode_pad, curve_str, str(config.bit_depth),
            )
        self._fields(
            _STYLE_MUTED,
            "Brightness {}/254  |  playback speed {}x",
            str(config.brightness), f"{speed:.3g}",
        )
        self._fields(
            _STYLE_MUTED,
            "Dither temporal {}  |  spatial {}{}",
            "n/a" if weighted else ("on" if config.quant_dither else "off"),
            f"{config.dither:.0f}",
            " (offscreen: not applied)" if config.offscreen else "",
        )
        fps_style = _STYLE_WARNING if consumed * hz < config.fps * 0.9 else _STYLE_GOOD
        self._fields(
            fps_style,
            "Content FPS {}  / target {}  |  submitted {} fps",
            f"{consumed * hz:7.1f}", str(config.fps), f"{submitted * hz:7.1f}",
        )
        if config.offscreen:
            self._fields(
                _STYLE_MUTED,
                "Panel refresh {}  (offscreen: no GPIO scanning)",
                "    n/a",
            )
        else:
            cycle = ((stats["scan_ns"] - prev["scan_ns"]) / scanned / 1e6
                     if scanned else 0.0)
            self._fields(
                _STYLE_ACCENT,
                "Panel refresh {} Hz  |  cycle {} ms  |  map {} fps",
                f"{scanned * hz:7.1f}", f"{cycle:.3f}", f"{mapped * hz:.1f}",
            )
            oe_str = (
                f"PIO-DMA(u={stats['pio_dma_underruns']})"
                if stats["pio_oe_active"] and stats["pio_dma_underruns"]
                else ("PIO-DMA" if stats["pio_oe_active"] else "RIO-SW")
            )
            self._fields(
                _STYLE_GOOD if stats["rt_active"] else _STYLE_MUTED,
                "Scanner RT {}  |  mlock {}  |  OE {}  |  camera {}  |  trim {}  |  blank pause {} us",
                "FIFO" if stats["rt_active"] else "default",
                "locked" if stats["mem_locked"] else "unlocked",
                oe_str,
                "on" if config.video_record else "off",
                "on" if config.auto_trim_dark else "off",
                str(config.frame_pause_us),
            )
        self._fields(
            _STYLE_ACCENT,
            "CPU {}% (2s avg; 100% = 1 core)  |  RSS {}",
            f"{cpu_percent:6.1f}", memory,
        )
        drops_delta = stats["dropped"] - prev["dropped"]
        queue_style = (
            _STYLE_ERROR if drops_delta > 0 else
            _STYLE_WARNING if stats["queue_occupancy"] == config.queue_depth else _STYLE_NORMAL
        )
        self._fields(
            queue_style,
            "Input queue {}/{}  |  map drops +{}  / total {}",
            str(stats["queue_occupancy"]), str(config.queue_depth),
            str(drops_delta), str(stats["dropped"]),
        )
        last_latency = stats["latency_ns"] / 1e6
        lat_style = _STYLE_WARNING if latency > 1000.0 / config.fps else _STYLE_NORMAL
        self._fields(
            lat_style,
            "Latency avg {} ms  |  last {} ms (submit -> consume)",
            f"{latency:7.3f}", f"{last_latency:7.3f}",
        )
        self._fields(
            _STYLE_MUTED,
            "Stage ms/frame: render {}  wait {}  map {}  copy {}",
            f"{render:.3f}", f"{wait:.3f}", f"{map_ms:.3f}", f"{copy_ms:.3f}",
        )
        self._fields(
            _STYLE_MUTED,
            "Totals: submitted {}  consumed {}  scans {}",
            str(stats["submitted"]), str(stats["consumed"]), str(stats["scanned"]),
        )
        self._fields(_STYLE_NORMAL, "Source: {}", source[:400])
        if self.terminal:
            self._stream.write("\033[J")
        else:
            self._stream.write("\n")
        self._stream.flush()
        self._previous = stats
        self._previous_ns = now
        self._previous_cpu = cpu

    def end(self) -> None:
        if self.terminal:
            self._stream.write("\033[?25h\033[?1049l")
            self._stream.flush()
            self.terminal = False
        self.enabled = False


_BASIC_HELP = """\
HUB75 Python Runtime CLI - drive LED matrix panels with shaders, video, text, or CPU graphics.

Usage:
  taskset -c 0-2 python -m hub75gpu [OPTIONS]   (Pi 5 GPIO output, default)
  python -m hub75gpu --offscreen [OPTIONS]      (render offscreen, no GPIO)

Display & Topology:
      --gpio                  Physical Pi 5 GPIO output (default; requires CPU3 scanner)
      --offscreen             Disable GPIO output (safe for testing on any host)
  -W, --width N               Total canvas width in pixels (default: 64)
  -H, --height N              Total canvas height in pixels (default: 64)
      --panel-width N         Single panel width in pixels (default: 64)
      --panel-height N        Single panel height in pixels (default: 64)
  -p, --ports N               Parallel HUB75 ports, 1..3 (default: height / panel-height)
  -c, --chains N              Chained panels per port, 1..16 (default: width / panel-width)
  -f, --fps N                 Target content frame rate (default: 60)
  -b, --brightness N          LED brightness, 0..254; 0=off, 254=max (default: 200)

Media (Shader / Video - requires GPU build):
  -i, --file PATH             Play a GLSL shader (.glsl/.frag/.fs) or video (.mp4/.mkv/...)
  -l, --loop                  Loop video playback continuously
  -s, --speed N               Playback speed multiplier, 0.001..100 (default: 1.0)
      --fxaa                  Enable native-resolution FXAA anti-aliasing on shaders
      --bloom N               GPU bloom glow strength on shaders, 0..4 (default: 0/off)
      --bloom-threshold N     Bloom bright-pass threshold, 0..1 (default: 0.65)

Text Overlay (composited on top of background, or black if standalone):
  -t, --text TEXT             Message to display; use '-' to read messages from stdin
      --font DIR              SDF font directory (default: assets/roboto)
      --text-size N           Font height in pixels, 0<N<=256 (default: 16)
      --text-color HEX        Fill color as RRGGBB[AA] (default: FFFFFFFF)
      --text-position X:Y     Starting X:Y position in pixels (default: 2:2)
      --text-speed N          Scroll speed in pixels per second; 0=static (default: 20)

Run Control & Help:
      --seconds N|forever     Stop after N seconds, or 'forever' (default: forever)
  -v, --verbose               Show live runtime stats dashboard on stderr (500 ms)
      --doctor                Run read-only environment & Pi 5 readiness check
  -h, --help                  Show this quick reference
      --help-all              Show all options (BCM tuning, hardware, full text, benchmarks)

Examples:
  # Play a shader on a 3x3 64px matrix (192x192) with live stats:
  taskset -c 0-2 python -m hub75gpu -W 192 -H 192 -b 120 -i shaders/cartoon.glsl -v

  # Loop a video with scrolling green text overlay:
  taskset -c 0-2 python -m hub75gpu -W 192 -H 192 -i clip.mp4 -l -t "Hello HUB75!" --text-color 00FF80

  # Test offscreen without hardware for 5 seconds:
  python -m hub75gpu --offscreen -W 128 -H 64 -t "Test" --seconds 5 -v
"""

_EXTENDED_HELP = """\
HUB75 Python Runtime CLI - Full Option Reference

Usage:
  taskset -c 0-2 python -m hub75gpu [OPTIONS]   (Pi 5 GPIO output, default)
  python -m hub75gpu --offscreen [OPTIONS]      (render offscreen, no GPIO)

================================================================================
DISPLAY & PANEL TOPOLOGY
================================================================================
      --gpio                  Physical Pi 5 GPIO output (default). The scanner thread
                              pins itself to isolated CPU3; launch the process with
                              'taskset -c 0-2' so render/mapper threads stay off CPU3.
      --offscreen             Render RGBA frames without opening GPIO or scanning.
                              Works on any host; BCM/dither/hardware flags are accepted
                              and validated but not scanned to pins.
  -W, --width N               Total display width in pixels, 1..4096 (default: 64).
  -H, --height N              Total display height in pixels, 1..4096 (default: 64).
      --panel-width N         Single physical panel width in pixels (default: 64).
      --panel-height N        Single physical panel height in pixels (default: 64).
  -p, --ports N               Parallel HUB75 output ports, 1..3. When omitted, inferred
                              as height / panel-height (height must be divisible).
  -c, --chains N              Daisy-chained panels per port, 1..16. When omitted, inferred
                              as width / panel-width (width must be divisible).
  -f, --fps N                 Target content frame rate in frames/sec (default: 60).
                              Independent of physical panel refresh rate (Hz).
      --panel-order ORDER     LED subpixel channel order: rgb|rbg|grb|gbr|brg|bgr
                              (default: rgb).
      --mapping MODE          Panel coordinate mapping: none|flip|mirror|mirror-flip|u
                              (default: none).

================================================================================
MEDIA PLAYBACK (GPU BUILD ONLY)
================================================================================
  -i, --file PATH             Play a shader or local video; type is selected by file
                              extension (case-insensitive):
                                Shaders: .glsl .frag .fs
                                Videos:  .mp4 .m4v .mkv .webm .mov .avi .mpg .mpeg .ts .y4m
  -l, --loop                  Repeat video playback at EOF (also resets overlay clock).
  -s, --speed N               Time scale for shader/video playback, 0.001..100
                              (default: 1.0). Requires --file. Scales text overlay
                              animation speed proportionally; independent of --fps.
      --preserve-aspect       Fit video with centered black bars instead of stretching
                              to fill the display (default: stretch).
      --video-shader PATH     Apply a Shadertoy-compatible GLSL post-process shader
                              (.glsl/.frag/.fs) to decoded video frames on iChannel0.
                              Requires --file with a video. Compatible with --fxaa
                              and --bloom.
      --fxaa                  Enable native-resolution GPU FXAA anti-aliasing on
                              shader output (works with shader --file or --video-shader).
      --bloom N               Enable half-resolution GPU bloom glow post-pass on
                              shader output with strength N in 0..4 (default: 0/off).
                              Compatible with --fxaa and --video-shader.
      --bloom-threshold N     Bright-pass extraction threshold for --bloom in 0..1
                              (default: 0.65). Lower values bloom more midtones.

================================================================================
COLOR, BRIGHTNESS & DITHERING
================================================================================
  -b, --brightness N          Overall LED drive level, 0..254 (default: 200).
                              0 = black/off, 254 = maximum drive.
  -d, --dither N              Fixed spatial dithering strength, integer 0..10
                              (default: 0/off). Perturbs dark tones before LUT lookup
                              to smooth low-brightness banding. Works in all output
                              modes; GPIO output only.
      --color-curve CURVE     Perceptual transfer curve (default: cie):
                                cie    Inverse CIE L* perceptual lightness curve
                                gamma  Power-law curve using --gamma exponent
      --gamma N               Gamma exponent when --color-curve gamma (default: 1.0).
      --temporal-dither       Enable temporal quantization dithering across refresh
                              cycles (default: off). [equal-slot mode only; GPIO only]
      --tone-mapping MODE     HDR tone mapping: none|aces|reinhard|hable|saturation|sigmoid
                              (default: none). [equal-slot mode only]
      --tone-level N          Tone mapping level parameter (default: 0.0).

================================================================================
HARDWARE SCANNING & WEIGHTED BCM TUNING
================================================================================
      --output-mode MODE      Bit-modulation & scan order (default: plane-major):
                                plane-major  Weighted BCM; scans all row pairs per
                                             bitplane before advancing. Best visual
                                             uniformity and least banding (recommended).
                                row-major    Weighted BCM; scans all bitplanes for a
                                             row pair before advancing.
                                equal-slot   Legacy fixed-slot BCM using --bit-depth.
                              Weighted modes require Pi 5 RIO for physical GPIO output.
      --pwm-bits N            PWM color bit depth for weighted BCM, 1..11 (default: 11).
                              Lower values raise refresh rate with fewer dark steps.
      --pwm-lsb-ns N          Base LSB pulse duration in nanoseconds for weighted BCM
                              (default: 130). Higher values brighten/slow scans.
      --bit-depth N           Slot count for legacy equal-slot mode, 32..64
                              (default: 64). [equal-slot mode only]
      --camera-mode           Split and interleave long MSB bitplanes into evenly-
                              weighted sub-frames to eliminate rolling-shutter flicker
                              and banding when filming panels with a camera
                              (default: off). [weighted modes only]
      --auto-trim-dark        At low brightness, automatically omit guaranteed-zero
                              upper bitplanes and compensate duty cycle to raise panel
                              refresh rate while preserving visual brightness
                              (default: off). [weighted modes only]
      --pio-oe                Use Pi 5 RP1 PIO DMA hardware-timed PIN_OE pulses instead
                              of software RIO delays (default: off). Reduces pulse
                              jitter; requires /dev/pio0 access (typically 'gpio' group).
                              [weighted modes only]
      --frame-pause-us N      Optional blanked (OE-high) pause after each complete
                              weighted scan cycle, 0..50000 us (default: 0).
                              [weighted modes only]
      --no-rt                 Disable best-effort SCHED_FIFO real-time priority and
                              mlockall() on the weighted GPIO scanner thread.
                              Normally runs non-root when CAP_SYS_NICE/CAP_IPC_LOCK
                              (or rtprio/memlock ulimits) are granted; otherwise prints
                              a notice at startup and continues normally.
      --queue-depth N         SPSC frame ring buffer depth (default: 4). Physical
                              weighted GPIO requires a power-of-two depth >= 2.

================================================================================
TEXT OVERLAY
================================================================================
Any text option enables the text overlay. Text is composited AFTER the background
(shader, video, 3D scene, upload, or CPU lines). With no background selected, the
background is solid black (add --lines N or --demo lines to draw behind text).

  -t, --text TEXT             Message to display (default: "NATIVE HUB75" when enabled).
                              Pass '-' to stream messages from stdin: blank lines
                              delimit records, embedded newlines become spaces, EOF
                              commits the last record (max 65535 bytes; non-blocking;
                              each new record replaces the active message).
      --font DIR              SDF font directory containing metrics.csv + glyph PNGs
                              (default: assets/roboto).
      --text-size N           Line height in pixels, 0 < N <= 256 (default: 16).
      --text-position X:Y     Initial top-left position in pixels (default: 2:2).
      --text-y N              Override only the vertical Y position in pixels.
      --text-direction X:Y    Scroll direction vector, components -1..1 (default: -1:0,
                              scrolling left).
      --text-speed N          Scroll speed in pixels per second (default: 20; 0 = static).
      --text-color HEX        Fill color as RRGGBB or RRGGBBAA, optional '#' prefix
                              (default: FFFFFFFF).
      --text-weight N         SDF stroke weight, 0 < N <= 4 (default: 1.0).
      --text-tracking N       Extra spacing between glyphs, -256..256 px (default: 0).
      --text-outline-color HEX
                              Outline color as RRGGBB[AA] (default: 000000FF).
      --text-outline-width N  Normalized outline width, 0..1; 0 disables outline
                              (default: 0.1).
      --text-style SPEC       Compact style tuple 'font:weight:color:outline:width'.
                              Empty fields keep current/default values. A bare font
                              name (no '/') resolves under assets/.
      --text-sine F:A:S       Vertical sine-wave deformation 'freq:amplitude:speed'
                              (default: off).
      --text-no-wrap          Disable horizontal scroll wraparound (default: wrap on).

================================================================================
BUILT-IN DEMOS, RUN CONTROL & DIAGNOSTICS
================================================================================
      --demo MODE             Built-in background when --file is not set (default: lines):
                                lines   Animated CPU line stress test (--lines N)
                                scene   Rotating 3D cube CPU renderer (--shadows)
                                upload  Raw CPU RGBA frame upload benchmark
      --lines N               Number of CPU lines in 'lines' demo (default: 512).
                              Also adds lines behind standalone text when specified.
      --shadows               Enable shadow mapping for '--demo scene'.
      --retained              Run CPU/scene/text drawlists on the runtime's internal
                              retained playback thread (Display.play) instead of
                              the CLI's manual frame loop.
      --seconds N|forever     Wall-clock run limit in seconds (float > 0), or 'forever'
                              / '-1' (default: forever; stop with Ctrl+C / SIGTERM).
  -n, --frames N              Stop after N measured frames (after --warmup).
      --warmup N              Warmup frames excluded from frame count (default: 50).
  -o, --dump-rgba PATH        Write final framebuffer as raw RGBA8 bytes (WxHx4) on exit.
  -v, --verbose               Live runtime dashboard on stderr (500 ms refresh; honors
                              NO_COLOR; uses alternate screen on interactive TTYs).
      --doctor                Run a read-only preflight check of build capabilities,
                              CPU3 isolation, taskset affinity, /dev/gpiomem0, /dev/pio0,
                              and RT/mlock limits, then exit without opening GPIO.
  -h, --help                  Show basic help (most common options and examples).
      --help-all              Show this full option reference.
"""


def _cpulist_has(spec: str, target: int) -> bool:
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            try:
                lo, hi = int(lo_s), int(hi_s)
            except ValueError:
                return False
            if lo <= target <= hi:
                return True
        else:
            try:
                if int(part) == target:
                    return True
            except ValueError:
                return False
    return False


def _read_cap_eff() -> int:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("CapEff:"):
                return int(line.split(":", 1)[1].strip(), 16)
    except OSError:
        pass
    return 0


def _run_doctor() -> None:
    caps = h.capabilities()
    print("HUB75 Python Runtime Doctor (read-only preflight check)\n")
    print(f"[OK]   Runtime: ABI {caps['abi']}, backend '{caps['backend']}', build '{caps['build']}'")
    flags = " ".join(
        f"{name}={'yes' if caps.get(name) else 'no'}"
        for name in ("cpu", "shader", "video", "text", "png", "jpeg", "gpio", "neon")
    )
    print(f"       Capabilities: {flags}")
    if not caps.get("shader") or not caps.get("video"):
        print("[INFO] Shader/video support is not compiled in (CPU-only build).")
        print("       To enable: install GLES/EGL/GBM + FFmpeg dev libs, then:")
        print("       HUB75_BACKEND=gpu pip install --force-reinstall ./python")

    model = ""
    try:
        model = Path("/proc/device-tree/model").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace").strip()
    except OSError:
        pass
    is_pi5 = "Raspberry Pi 5" in model
    if model:
        tag = "[OK]  " if is_pi5 else "[INFO]"
        print(f"{tag} Platform: {model} ({platform.machine()})")
    else:
        print(f"[INFO] Platform: {platform.system()} {platform.machine()} (not a Raspberry Pi 5; use --offscreen)")

    isolated = ""
    try:
        isolated = Path("/sys/devices/system/cpu/isolated").read_text().strip()
    except OSError:
        pass
    if _cpulist_has(isolated, 3):
        print(f"[OK]   CPU3 isolation: isolated CPUs = '{isolated}'")
    elif is_pi5:
        print(f"[WARN] CPU3 isolation: CPU 3 is not isolated (isolated='{isolated or 'none'}').")
        print("       Fix: sudo python3 configure-system.py --dry-run  (then without --dry-run & reboot)")
    else:
        print(f"[INFO] CPU3 isolation: not active (isolated='{isolated or 'none'}'; only required for Pi 5 GPIO)")

    try:
        affinity = sorted(os.sched_getaffinity(0))
        cpulist = ",".join(str(c) for c in affinity)
        ncpus = os.cpu_count() or 1
        if 3 not in affinity and ncpus >= 4:
            print(f"[OK]   Process affinity: CPUs {{{cpulist}}} (CPU 3 kept free for scanner)")
        elif is_pi5 and 3 in affinity:
            print(f"[WARN] Process affinity: CPUs {{{cpulist}}} includes CPU 3.")
            print("       Fix: launch physical GPIO runs with 'taskset -c 0-2 python -m hub75gpu ...'")
        else:
            print(f"[INFO] Process affinity: CPUs {{{cpulist}}} (for Pi 5 GPIO, launch with 'taskset -c 0-2')")
    except (AttributeError, OSError):
        pass

    for dev_path, role in (
        ("/dev/gpiomem0", "Pi 5 RIO GPIO"),
        ("/dev/pio0", "Pi 5 RP1 PIO (--pio-oe, optional)"),
    ):
        if not os.path.exists(dev_path):
            tag = "[WARN]" if (dev_path == "/dev/gpiomem0" and is_pi5) else "[INFO]"
            print(f"{tag} Device {dev_path} ({role}): not present")
        elif os.access(dev_path, os.R_OK | os.W_OK):
            print(f"[OK]   Device {dev_path} ({role}): readable & writable")
        else:
            print(f"[WARN] Device {dev_path} ({role}): permission denied.")
            print("       Fix: sudo usermod -aG gpio $USER  (then log out and back in)")

    rt_cur, _ = resource.getrlimit(resource.RLIMIT_RTPRIO)
    ml_cur, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    cap_eff = _read_cap_eff()
    can_rt = bool(cap_eff & (1 << 23)) or rt_cur > 0
    can_mlock = bool(cap_eff & (1 << 14)) or ml_cur == resource.RLIM_INFINITY or ml_cur >= 64 * 1024 * 1024
    if can_rt and can_mlock:
        print("[OK]   Real-time scanner: SCHED_FIFO and mlockall available non-root")
    else:
        print(f"[INFO] Real-time scanner: SCHED_FIFO={'yes' if can_rt else 'no'} "
              f"mlock={'yes' if can_mlock else 'no'} (best-effort; output still works).")
        print("       Optional: grant CAP_SYS_NICE/CAP_IPC_LOCK or raise rtprio/memlock ulimits.")

    print("\nNext steps:")
    print('  Offscreen test: python -m hub75gpu --offscreen -W 128 -H 64 -t "Hello" --seconds 3 -v')
    print("  Pi 5 GPIO run:  taskset -c 0-2 python -m hub75gpu -W 192 -H 192 -i shaders/cartoon.glsl -v")


class _DoctorAction(argparse.Action):
    """Run read-only environment preflight check and exit 0."""

    def __init__(self, option_strings: list[str], dest: str, **kwargs: Any):
        super().__init__(option_strings, dest, nargs=0, default=argparse.SUPPRESS, **kwargs)

    def __call__(self, parser: argparse.ArgumentParser, namespace: argparse.Namespace,
                 values: Any, option_string: str | None = None) -> None:
        _run_doctor()
        parser.exit(0)


class _HelpAction(argparse.Action):
    """Print preformatted basic or extended help and exit 0."""

    def __init__(self, option_strings: list[str], dest: str, *, text: str, **kwargs: Any):
        self._text = text
        super().__init__(option_strings, dest, nargs=0, default=argparse.SUPPRESS, **kwargs)

    def __call__(self, parser: argparse.ArgumentParser, namespace: argparse.Namespace,
                 values: Any, option_string: str | None = None) -> None:
        sys.stdout.write(self._text)
        sys.stdout.flush()
        parser.exit(0)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hub75gpu",
        usage="python -m hub75gpu [OPTIONS]  (use -h for help, --help-all for all options)",
        add_help=False,
        allow_abbrev=False,
    )
    p.add_argument("-h", "--help", action=_HelpAction, text=_BASIC_HELP)
    p.add_argument("--help-all", action=_HelpAction, text=_EXTENDED_HELP)
    p.add_argument("--doctor", action=_DoctorAction)

    p.add_argument("--demo", choices=("lines", "scene", "upload"), default=None)
    p.add_argument("--retained", action="store_true")
    p.add_argument("--shadows", action="store_true")

    p.add_argument("-W", "--width", type=int, default=64)
    p.add_argument("-H", "--height", type=int, default=64)
    p.add_argument("-p", "--ports", type=int, default=None)
    p.add_argument("-c", "--chains", type=int, default=None)
    p.add_argument("--panel-width", type=int, default=64)
    p.add_argument("--panel-height", type=int, default=64)
    p.add_argument("-f", "--fps", type=int, default=60)
    p.add_argument("--bit-depth", type=int, default=64)
    p.add_argument("--queue-depth", type=int, default=4)

    p.add_argument("--output-mode", choices=("plane-major", "row-major", "equal-slot"),
                   default="plane-major")
    p.add_argument("--pwm-bits", type=int, default=11)
    p.add_argument("--pwm-lsb-ns", type=int, default=130)
    p.add_argument("--frame-pause-us", type=int, default=0)
    p.add_argument("--no-rt", action="store_true")
    p.add_argument("--pio-oe", action="store_true")
    p.add_argument("--camera-mode", action="store_true")
    p.add_argument("--auto-trim-dark", action="store_true")
    p.add_argument("--color-curve", choices=("cie", "gamma"), default="cie")
    p.add_argument("--gamma", type=str, default="1.0")
    p.add_argument("-b", "--brightness", type=str, default="200")
    p.add_argument("-d", "--dither", type=str, default="0")
    p.add_argument("--temporal-dither", action="store_true")
    p.add_argument("--tone-mapping", choices=tuple(_TONE_MAPPING_MAP), default="none")
    p.add_argument("--tone-level", type=str, default="0.0")
    p.add_argument("--panel-order", type=str.lower, choices=tuple(_PANEL_ORDER_MAP), default="rgb")
    p.add_argument("--mapping", type=str.lower, choices=tuple(_MAPPING_MAP), default="none")

    p.add_argument("--seconds", type=str, default=None)
    p.add_argument("-n", "--frames", type=str, default=None)
    p.add_argument("--warmup", type=str, default="50")
    p.add_argument("--lines", type=str, default=None)

    p.add_argument("-i", "--file", type=str, default=None)
    p.add_argument("--video-shader", type=str, default=None)
    p.add_argument("-l", "--loop", action="store_true")
    p.add_argument("-s", "--speed", type=str, default=None)
    p.add_argument("--fxaa", action="store_true")
    p.add_argument("--bloom", type=str, default=None)
    p.add_argument("--bloom-threshold", dest="bloom_threshold", type=str, default=None)
    p.add_argument("--preserve-aspect", action="store_true")

    p.add_argument("--font", dest="_text_font", action=_TextOptionAction, kind="font")
    p.add_argument("-t", "--text", dest="_text_message", action=_TextOptionAction, kind="message")
    p.add_argument("--text-size", dest="_text_size", action=_TextOptionAction, kind="size")
    p.add_argument("--text-position", dest="_text_position", action=_TextOptionAction, kind="position")
    p.add_argument("--text-y", dest="_text_y", action=_TextOptionAction, kind="y")
    p.add_argument("--text-direction", dest="_text_direction", action=_TextOptionAction, kind="direction")
    p.add_argument("--text-speed", dest="_text_speed", action=_TextOptionAction, kind="speed")
    p.add_argument("--text-color", dest="_text_color", action=_TextOptionAction, kind="color")
    p.add_argument("--text-weight", dest="_text_weight", action=_TextOptionAction, kind="weight")
    p.add_argument("--text-tracking", dest="_text_tracking", action=_TextOptionAction, kind="tracking")
    p.add_argument("--text-outline-color", dest="_text_outline_color", action=_TextOptionAction, kind="outline_color")
    p.add_argument("--text-outline-width", dest="_text_outline_width", action=_TextOptionAction, kind="outline_width")
    p.add_argument("--text-style", dest="_text_style", action=_TextOptionAction, kind="style")
    p.add_argument("--text-sine", dest="_text_sine", action=_TextOptionAction, kind="sine")
    p.add_argument("--text-no-wrap", dest="_text_no_wrap", nargs=0, action=_TextOptionAction, kind="no_wrap")

    p.add_argument("-o", "--dump-rgba", dest="dump_rgba", type=str, default=None)
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--gpio", dest="gpio", action="store_true", default=True)
    p.add_argument("--offscreen", dest="gpio", action="store_false")
    return p


def _make_text_overlay(opts: _TextOptions) -> tuple[h.Font, h.Text, h.DrawList]:
    font = h.Font(opts.font, size=opts.size)
    text_res = h.Text(
        font,
        opts.message,
        position=(opts.position[0], opts.position[1]),
        color=opts.color,
        speed=opts.speed,
        direction=(opts.direction[0], opts.direction[1]),
    )
    text_res.weight = opts.weight
    text_res.tracking = opts.tracking
    text_res.outline_color = opts.outline_color
    text_res.outline_width = opts.outline_width
    text_res.sine = opts.sine
    text_res.wrap = opts.wrap
    overlay = h.DrawList().text(text_res)
    return font, text_res, overlay


def main(argv: list[str] | None = None) -> None:
    p = _build_parser()
    ns = argparse.Namespace(text_options=_TextOptions())
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    args = p.parse_args(_normalize_argv(raw_argv), namespace=ns)
    text_opts: _TextOptions = args.text_options

    # Parse and validate numeric options cleanly before any display/file access.
    brightness = _parse_strict_int(args.brightness)
    if brightness is None or not 0 <= brightness <= 254:
        p.error(f"--brightness must be in 0..254 (got {args.brightness!r})")

    dither = _parse_strict_int(args.dither)
    if dither is None or not 0 <= dither <= 10:
        p.error(f"--dither must be an integer in 0..10 (got {args.dither!r})")

    gamma = _parse_finite_float(args.gamma)
    if gamma is None:
        p.error(f"invalid value {args.gamma!r} for --gamma")

    tone_level = _parse_finite_float(args.tone_level)
    if tone_level is None:
        p.error(f"invalid value {args.tone_level!r} for --tone-level")

    for opt_name, val in (
        ("--width", args.width),
        ("--height", args.height),
        ("--panel-width", args.panel_width),
        ("--panel-height", args.panel_height),
        ("--ports", args.ports),
        ("--chains", args.chains),
        ("--fps", args.fps),
        ("--bit-depth", args.bit_depth),
        ("--pwm-bits", args.pwm_bits),
        ("--queue-depth", args.queue_depth),
    ):
        if val is not None and not 0 <= val <= 1_000_000:
            p.error(f"invalid value {val!r} for {opt_name}")

    if not 0 <= args.pwm_lsb_ns <= 0xFFFFFFFF:
        p.error(f"invalid value {args.pwm_lsb_ns!r} for --pwm-lsb-ns")

    if not 0 <= args.frame_pause_us <= 50000:
        p.error(f"--frame-pause-us must be in 0..50000 (got {args.frame_pause_us!r})")

    speed_set = args.speed is not None
    speed = 1.0
    if speed_set:
        parsed_speed = _parse_finite_float(args.speed)
        if parsed_speed is None or not 0.001 <= parsed_speed <= 100.0:
            p.error(f"--speed must be finite and in 0.001..100 (got {args.speed!r})")
        speed = parsed_speed

    bloom_set = args.bloom is not None
    shader_bloom = 0.0
    if bloom_set:
        parsed_bloom = _parse_finite_float(args.bloom)
        if parsed_bloom is None or not 0.0 <= parsed_bloom <= 4.0:
            p.error(f"--bloom must be finite and in 0..4 (got {args.bloom!r})")
        shader_bloom = parsed_bloom

    bloom_threshold_set = args.bloom_threshold is not None
    bloom_threshold = 0.65
    if bloom_threshold_set:
        parsed_threshold = _parse_finite_float(args.bloom_threshold)
        if parsed_threshold is None or not 0.0 <= parsed_threshold <= 1.0:
            p.error(f"--bloom-threshold must be finite and in 0..1 (got {args.bloom_threshold!r})")
        bloom_threshold = parsed_threshold

    frames: int | None = None
    if args.frames is not None:
        frames = _parse_strict_int(args.frames)
        if frames is None or frames <= 0 or frames > 1_000_000:
            p.error(f"invalid value {args.frames!r} for --frames")

    warmup = _parse_strict_int(args.warmup)
    if warmup is None or warmup < 0 or warmup > 1_000_000:
        p.error(f"invalid value {args.warmup!r} for --warmup")

    lines_set = args.lines is not None
    lines = 512
    if lines_set:
        parsed_lines = _parse_strict_int(args.lines)
        if parsed_lines is None or parsed_lines < 0 or parsed_lines > 1_000_000:
            p.error(f"invalid value {args.lines!r} for --lines")
        lines = parsed_lines

    seconds_set = args.seconds is not None
    seconds: float | None
    if not seconds_set or args.seconds in ("forever", "-1"):
        seconds = None
    else:
        parsed_seconds = _parse_finite_float(args.seconds)
        if parsed_seconds is None or not 0.0 < parsed_seconds <= 1_000_000.0:
            p.error(f"--seconds must be in (0, 1000000], '-1', or 'forever' (got {args.seconds!r})")
        seconds = parsed_seconds

    output_mode = _OUTPUT_MODE_MAP[args.output_mode]
    is_weighted = output_mode in (h.OutputMode.WEIGHTED_BCM, h.OutputMode.WEIGHTED_BCM_PLANE_MAJOR)

    if is_weighted and args.temporal_dither:
        p.error("--temporal-dither requires --output-mode equal-slot; "
                "weighted modes support spatial dithering (-d/--dither) only")
    if not is_weighted and args.pio_oe:
        p.error("--pio-oe requires a weighted output mode (plane-major or row-major)")
    if not is_weighted and args.camera_mode:
        p.error("--camera-mode requires a weighted output mode (plane-major or row-major)")
    if not is_weighted and args.auto_trim_dark:
        p.error("--auto-trim-dark requires a weighted output mode (plane-major or row-major)")

    # Resolve media/demo options.
    file_path: Path | None = None
    explicit_demo: str | None = args.demo

    if args.file is not None:
        if explicit_demo is not None:
            p.error("--demo cannot be combined with --file")
        file_kind = _classify_file(args.file)
        if file_kind is None:
            p.error(f"unsupported file type for --file {args.file!r}; expected shader "
                    "(.glsl, .frag, .fs) or video "
                    "(.mp4, .m4v, .mkv, .webm, .mov, .avi, .mpg, .mpeg, .ts, .y4m)")
        resolved_mode = file_kind
        file_path = Path(args.file)
    elif explicit_demo is not None:
        if explicit_demo == "upload" and args.retained:
            p.error("--demo upload cannot be combined with --retained")
        resolved_mode = explicit_demo
    elif text_opts.enabled:
        resolved_mode = "text"
    else:
        resolved_mode = "lines"

    if args.shadows and resolved_mode != "scene":
        p.error("--shadows requires --demo scene")

    is_media = resolved_mode in ("shader", "video")
    shader_fxaa = bool(args.fxaa)
    video_shader: Path | None = None
    if args.video_shader is not None:
        if not args.video_shader:
            p.error("missing value for --video-shader")
        if resolved_mode != "video":
            p.error("--video-shader requires --file with a video")
        if _classify_file(args.video_shader) != "shader":
            p.error(f"--video-shader requires a GLSL shader (.glsl, .frag, .fs), got {args.video_shader!r}")
        video_shader = Path(args.video_shader)

    dump_rgba: Path | None = None
    if args.dump_rgba is not None:
        if not args.dump_rgba:
            p.error("missing value for --dump-rgba")
        dump_rgba = Path(args.dump_rgba)

    if speed_set and not is_media:
        p.error("--speed requires --file")
    if shader_fxaa and resolved_mode != "shader" and video_shader is None:
        p.error("--fxaa requires --file with a GLSL shader (or --video-shader)")
    if bloom_set and resolved_mode != "shader" and video_shader is None:
        p.error("--bloom requires --file with a GLSL shader (or --video-shader)")
    if bloom_threshold_set and shader_bloom <= 0.0:
        p.error("--bloom-threshold requires --bloom > 0")

    # Infer chains/ports when omitted, rejecting non-divisible dimensions.
    chains = args.chains
    ports = args.ports
    if chains is None:
        if args.panel_width <= 0 or args.width <= 0 or args.width % args.panel_width != 0:
            p.error("dimensions must be multiples of panel size to infer chains/ports")
        chains = args.width // args.panel_width
    if ports is None:
        if args.panel_height <= 0 or args.height <= 0 or args.height % args.panel_height != 0:
            p.error("dimensions must be multiples of panel size to infer chains/ports")
        ports = args.height // args.panel_height

    if is_media:
        assert file_path is not None
        if not file_path.is_file():
            p.error(f"{resolved_mode} requires an existing local file: {file_path}")
    if video_shader is not None and not video_shader.is_file():
        p.error(f"--video-shader requires an existing local file: {video_shader}")

    caps = h.capabilities()
    if is_media and not caps.get(resolved_mode):
        p.error(f"{resolved_mode} support is not compiled into this Python extension. "
                "From the repository root rebuild it with: "
                "(cd python && HUB75_BACKEND=gpu python3 setup.py build_ext --inplace)")
    if video_shader is not None and not caps.get("shader"):
        p.error("shader support is not compiled into this Python extension. "
                "From the repository root rebuild it with: "
                "(cd python && HUB75_BACKEND=gpu python3 setup.py build_ext --inplace)")

    config = h.DisplayConfig(
        width=args.width,
        height=args.height,
        panel_width=args.panel_width,
        panel_height=args.panel_height,
        ports=ports,
        chains=chains,
        bit_depth=args.bit_depth,
        fps=args.fps,
        brightness=brightness,
        queue_depth=args.queue_depth,
        panel_order=_PANEL_ORDER_MAP[args.panel_order],
        mapping=_MAPPING_MAP[args.mapping],
        tone_mapping=_TONE_MAPPING_MAP[args.tone_mapping],
        gamma=gamma,
        dither=float(dither),
        tone_level=tone_level,
        offscreen=not args.gpio,
        quant_dither=args.temporal_dither,
        video_preserve_aspect=args.preserve_aspect,
        output_mode=output_mode,
        pwm_bits=args.pwm_bits,
        pwm_lsb_ns=args.pwm_lsb_ns,
        color_curve=h.ColorCurve.CIE if args.color_curve == "cie" else h.ColorCurve.GAMMA,
        frame_pause_us=args.frame_pause_us,
        rt_sched=not args.no_rt,
        pio_oe=args.pio_oe,
        video_record=args.camera_mode,
        auto_trim_dark=args.auto_trim_dark,
    )

    # Decide retained vs manual execution path (matches example_runtime: media || retained).
    if is_media:
        use_retained = True
    elif resolved_mode == "upload":
        use_retained = False
    else:
        use_retained = bool(args.retained)

    video_loop = bool(args.loop)

    # Prepare content resources.
    batch: h.DrawList | None = None
    pixels: bytes | None = None
    font_res: h.Font | None = None
    text_res: h.Text | None = None
    overlay: h.DrawList | None = None

    try:
        if resolved_mode == "scene":
            scene = h.Scene3D()
            mesh = h.Mesh.cube()
            mesh.set_color((255, 120, 30))
            ang_vel = (0.3, 0.7, 0.0) if use_retained else (0.0, 0.0, 0.0)
            scene.add(mesh, angular_velocity=ang_vel)
            scene.directional_light(shadows=args.shadows)
            batch = h.DrawList().clear().render(scene, h.Camera(aspect=args.width / args.height))
        elif resolved_mode == "upload":
            total_px = args.width * args.height
            buf = bytearray(total_px * 4)
            for idx in range(total_px):
                off = idx * 4
                buf[off] = (idx * 17) & 0xFF
                buf[off + 1] = (idx * 31) & 0xFF
                buf[off + 2] = (idx * 47) & 0xFF
                buf[off + 3] = 255
            pixels = bytes(buf)
        elif not is_media:
            batch = h.DrawList().clear()
            if not text_opts.enabled or lines_set or explicit_demo == "lines":
                for i in range(lines):
                    batch.line(
                        i % args.width, (i * 3) % args.height,
                        (i * 7) % args.width, (i * 11) % args.height,
                        ((i * 17) & 0xFF, (i * 31) & 0xFF, (i * 47) & 0xFF),
                    )

        if text_opts.enabled:
            font_res, text_res, overlay = _make_text_overlay(text_opts)
            if use_retained and not is_media:
                assert batch is not None
                batch.text(text_res)
    except (h.Error, OSError, ValueError) as exc:
        sys.stderr.write(f"runtime: {exc}\n")
        sys.exit(1)

    source = (
        str(file_path) if is_media and file_path is not None else
        "CPU scene" if resolved_mode == "scene" else
        "RGBA upload" if resolved_mode == "upload" else
        text_opts.font if (text_opts.enabled and not lines_set and explicit_demo is None)
        else "CPU drawlist"
    )

    if not args.verbose:
        print(caps)

    stdin_reader: _StdinTextReader | None = None
    dashboard = _Dashboard(args.verbose)
    runtime_error: Exception | None = None

    try:
        if text_opts.enabled and text_opts.stdin_text:
            stdin_reader = _StdinTextReader(sys.stdin.fileno())
        with h.Display(config) as display:
            dashboard.begin(display)
            try:
                deadline = None if seconds is None else time.monotonic() + seconds
                if use_retained:
                    if resolved_mode == "shader":
                        assert file_path is not None
                        shader_kwargs: dict[str, Any] = {}
                        if speed_set:
                            shader_kwargs["time_scale"] = speed
                        if shader_fxaa:
                            shader_kwargs["fxaa"] = True
                        if shader_bloom > 0.0:
                            shader_kwargs["bloom"] = shader_bloom
                        if bloom_threshold_set:
                            shader_kwargs["bloom_threshold"] = bloom_threshold
                        if overlay is not None:
                            shader_kwargs["overlay"] = overlay
                        playback = display.play_shader(file_path, **shader_kwargs)
                    elif resolved_mode == "video":
                        assert file_path is not None
                        video_kwargs: dict[str, Any] = {"loop": video_loop}
                        if speed_set:
                            video_kwargs["time_scale"] = speed
                        if overlay is not None:
                            video_kwargs["overlay"] = overlay
                        if video_shader is not None:
                            video_kwargs["shader"] = video_shader
                            if shader_fxaa:
                                video_kwargs["fxaa"] = True
                            if shader_bloom > 0.0:
                                video_kwargs["bloom"] = shader_bloom
                            if bloom_threshold_set:
                                video_kwargs["bloom_threshold"] = bloom_threshold
                        playback = display.play_video(file_path, **video_kwargs)
                    else:
                        assert batch is not None
                        playback = display.play(batch)
                    playback.ready(10)

                    # Fast sleep path for simple non-verbose timed playback
                    # (preserves zero-overhead sleep and mock time.sleep in tests).
                    if (not args.verbose and stdin_reader is None and
                            frames is None and seconds is not None):
                        time.sleep(seconds)
                    else:
                        warmed = warmup == 0
                        baseline = display.stats()["consumed"] if warmed else 0
                        while True:
                            if stdin_reader is not None and text_res is not None:
                                stdin_reader.poll(text_res)
                            dashboard.update(display, config, source, speed)
                            if deadline is not None and time.monotonic() >= deadline:
                                break
                            st = display.stats()
                            if not warmed and st["consumed"] >= warmup:
                                baseline = st["consumed"]
                                warmed = True
                            if frames is not None and warmed and st["consumed"] >= baseline + frames:
                                break
                            if not st["playing"]:
                                break
                            time.sleep(0.001)
                    playback.stop(5)
                else:
                    i = 0
                    target_total = None if frames is None else frames + warmup
                    pace = frames is None
                    while True:
                        if target_total is not None and i >= target_total:
                            break
                        if deadline is not None and time.monotonic() >= deadline:
                            break
                        if stdin_reader is not None and text_res is not None:
                            stdin_reader.poll(text_res)
                        dashboard.update(display, config, source, speed)
                        if i == warmup and warmup > 0:
                            display.flush(5)
                        frame_time = i / config.fps
                        with display.frame(timeout=1) as frame:
                            if pixels is not None:
                                frame.upload(pixels)
                            else:
                                assert batch is not None
                                frame.draw(batch, time=frame_time)
                            if overlay is not None:
                                frame.draw(overlay, time=frame_time)
                        i += 1
                        if pace:
                            step_end = time.monotonic() + 1.0 / config.fps
                            while True:
                                now_m = time.monotonic()
                                if now_m >= step_end or (deadline is not None and now_m >= deadline):
                                    break
                                if stdin_reader is not None and text_res is not None:
                                    stdin_reader.poll(text_res)
                                dashboard.update(display, config, source, speed)
                                time.sleep(min(0.01, step_end - now_m))
                display.flush(5)
                dashboard.update(display, config, source, speed, force=True)
            finally:
                dashboard.end()
            if dump_rgba is not None:
                dump_rgba.write_bytes(display.snapshot())
            print(display.stats())
    except KeyboardInterrupt:
        dashboard.end()
    except (h.Error, OSError, ValueError) as exc:
        dashboard.end()
        runtime_error = exc
    finally:
        if stdin_reader is not None:
            stdin_reader.close()
        for res in (overlay, text_res, font_res, batch):
            if res is not None:
                res.close()

    if runtime_error is not None:
        sys.stderr.write(f"runtime: {runtime_error}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
