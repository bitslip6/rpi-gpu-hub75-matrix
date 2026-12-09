"""CLI argument checks, composable text/stdin, dashboard, and native playback (always offscreen)."""
import contextlib
import fcntl
import io
import os
from pathlib import Path
import pty
import re
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time
import unittest
from unittest import mock
import zlib

import hub75gpu as h
from hub75gpu import __main__ as demo


def video_fixture(path: Path, *, frames: int = 3) -> None:
    # Real YUV4MPEG2 frames, no ffmpeg executable or encoder dependency.
    # Wide source -> square display allows verification of aspect-fit bars.
    frame_pixels = 8 * 4
    lumas = [64, 128, 192]
    body = b"".join(
        b"FRAME\n" + bytes((lumas[i % len(lumas)],)) * frame_pixels + bytes((128,)) * (2 * frame_pixels)
        for i in range(frames)
    )
    path.write_bytes(b"YUV4MPEG2 W8 H4 F10:1 Ip A1:1 C444\n" + body)


def red_video_fixture(path: Path, *, frames: int = 6) -> None:
    # 16x16 bright red Y4M stream matching tests/test_runtime_demo_cli.py.
    frame = b"FRAME\n" + bytes([81]) * 256 + bytes([90]) * 64 + bytes([240]) * 64
    path.write_bytes(b"YUV4MPEG2 W16 H16 F30:1 Ip A1:1 C420jpeg\n" + frame * frames)


def _png_gray(path: Path, width: int = 8, height: int = 8, *, fill: bool = True) -> None:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(
            ">I", zlib.crc32(kind + data) & 0xFFFFFFFF
        )

    pixels = b"".join(
        b"\0" + bytes(
            255 if (fill and 1 <= x < width - 1 and 1 <= y < height - 1) else 0
            for x in range(width)
        )
        for y in range(height)
    )
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(pixels))
        + chunk(b"IEND", b"")
    )


def font_fixture(directory: Path) -> None:
    """Self-contained ASCII SDF font fixture (works outside the repository checkout)."""
    directory.mkdir(parents=True, exist_ok=True)
    _png_gray(directory / "glyph.png", 8, 8, fill=True)
    _png_gray(directory / "narrow.png", 6, 8, fill=True)
    _png_gray(directory / "space.png", 4, 8, fill=False)
    lines = ["char,advance_width,bearing_x,bearing_y,width,height,path"]
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789":
        if ch in ("i", "I", "l", "1"):
            lines.append(f"{ch},6,0,0,6,8,narrow.png")
        else:
            lines.append(f"{ch},8,0,0,8,8,glyph.png")
    lines.append(" ,4,0,0,4,8,space.png")
    (directory / "metrics.csv").write_text("\n".join(lines) + "\n")


def _cli_subprocess(args: list[str], *, input: str | None = None,
                    cwd: Path | None = None, env: dict[str, str] | None = None,
                    timeout: float = 30) -> subprocess.CompletedProcess[str]:
    run_env = os.environ.copy() if env is None else env.copy()
    if cwd is not None and run_env.get("PYTHONPATH"):
        run_env["PYTHONPATH"] = os.pathsep.join(
            os.path.abspath(p) for p in run_env["PYTHONPATH"].split(os.pathsep) if p
        )
    return subprocess.run(
        [sys.executable, "-X", "faulthandler", "-m", "hub75gpu", *args],
        input=input, capture_output=True, text=True, cwd=cwd, env=run_env, timeout=timeout,
    )


class DemoArguments(unittest.TestCase):
    def invoke(self, args: list[str], *, video: bool = True, shader: bool = True):
        stdout, stderr = io.StringIO(), io.StringIO()
        caps = dict(h.capabilities(), video=video, shader=shader)
        with mock.patch.object(sys, "argv", ["hub75gpu", *args]), \
             mock.patch.object(h, "capabilities", return_value=caps), \
             mock.patch.object(h, "Display") as display, \
             mock.patch.object(demo.time, "sleep"), \
             contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            display.return_value.__enter__.return_value.stats.return_value = {
                "playing": False,
                "consumed": 0,
            }
            code = 0
            try:
                demo.main()
            except SystemExit as exc:
                code = exc.code
        return code, display, stdout.getvalue(), stderr.getvalue()

    def test_defaults_match_c_runtime_cli(self):
        # GPIO is the default (offscreen=False), brightness=200, plane-major,
        # chains/ports inferred, and --offscreen explicitly disables GPIO.
        code, display, _, error = self.invoke(["--frames", "1", "--warmup", "0"])
        self.assertEqual(code, 0, error)
        config = display.call_args.args[0]
        self.assertFalse(config.offscreen)
        self.assertEqual(config.brightness, 200)
        self.assertEqual(config.output_mode, h.OutputMode.WEIGHTED_BCM_PLANE_MAJOR)
        self.assertEqual((config.chains, config.ports), (1, 1))

        code, display, _, error = self.invoke([
            "--offscreen", "--output-mode", "row-major", "--frames", "1", "--warmup", "0",
        ])
        self.assertEqual(code, 0, error)
        config = display.call_args.args[0]
        self.assertTrue(config.offscreen)
        self.assertEqual(config.output_mode, h.OutputMode.WEIGHTED_BCM)

        # Last of --offscreen / --gpio wins.
        code, display, _, error = self.invoke([
            "--offscreen", "--gpio", "--frames", "1", "--warmup", "0",
        ])
        self.assertEqual(code, 0, error)
        self.assertFalse(display.call_args.args[0].offscreen)

        # Default --warmup is 50 (so --frames 1 submits 51 frames).
        code, display, _, error = self.invoke(["--offscreen", "--frames", "1"])
        self.assertEqual(code, 0, error)
        self.assertEqual(display.return_value.__enter__.return_value.frame.call_count, 51)

    def test_video_file_and_output_settings(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "clip.y4m"
            video_fixture(path)
            for output_mode, expected_mode in (
                ("plane-major", h.OutputMode.WEIGHTED_BCM_PLANE_MAJOR),
                ("row-major", h.OutputMode.WEIGHTED_BCM),
                ("equal-slot", h.OutputMode.EQUAL_SLOT),
            ):
                with self.subTest(output_mode=output_mode):
                    code, display, _, error = self.invoke([
                        "--offscreen", "-i", str(path), "-l", "--seconds", "5", "-b", "127",
                        "--preserve-aspect", "--output-mode", output_mode,
                        "--pwm-bits", "11", "--pwm-lsb-ns", "130", "--color-curve", "cie",
                    ])
                    self.assertEqual(code, 0, error)
                    config = display.call_args.args[0]
                    self.assertEqual(config.brightness, 127)
                    self.assertTrue(config.offscreen)
                    self.assertTrue(config.video_preserve_aspect)
                    self.assertEqual(config.output_mode, expected_mode)
                    instance = display.return_value.__enter__.return_value
                    instance.play_video.assert_called_once_with(path, loop=True)
                    instance.play.assert_not_called()
                    instance.play_video.return_value.ready.assert_called_once_with(10)
                    instance.play_video.return_value.stop.assert_called_once_with(5)

    def test_default_video_does_not_loop_without_flag(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "clip.y4m"
            video_fixture(path)
            code, display, _, error = self.invoke(["--file", str(path)])
            self.assertEqual(code, 0, error)
            config = display.call_args.args[0]
            self.assertEqual(config.brightness, 200)
            self.assertFalse(config.offscreen)
            self.assertFalse(hasattr(config, "gpio_cpu"))
            self.assertFalse(config.video_preserve_aspect)
            self.assertEqual(config.output_mode, h.OutputMode.WEIGHTED_BCM_PLANE_MAJOR)
            display.return_value.__enter__.return_value.play_video.assert_called_once_with(path, loop=False)

    def test_file_extension_dispatch_shader_and_video(self):
        with tempfile.TemporaryDirectory() as td:
            for ext in ("glsl", "FRAG", "Fs"):
                shader = Path(td) / f"demo.{ext}"
                shader.write_text("void mainImage(out vec4 c, in vec2 p) { c = vec4(1.0); }\n")
                with self.subTest(shader_ext=ext):
                    code, display, _, error = self.invoke([
                        "-i", str(shader), "--fxaa", "-s", "0.5",
                    ])
                    self.assertEqual(code, 0, error)
                    instance = display.return_value.__enter__.return_value
                    instance.play_shader.assert_called_once_with(
                        shader, time_scale=0.5, fxaa=True,
                    )
            shader = Path(td) / "glow.glsl"
            shader.write_text("void mainImage(out vec4 c, in vec2 p) { c = vec4(1.0); }\n")
            code, display, _, error = self.invoke([
                "-i", str(shader), "--bloom", "0.8", "--bloom-threshold", "0.5", "--fxaa",
            ])
            self.assertEqual(code, 0, error)
            instance = display.return_value.__enter__.return_value
            instance.play_shader.assert_called_once_with(
                shader, fxaa=True, bloom=0.8, bloom_threshold=0.5,
            )
            for ext in ("mp4", "M4V", "mkv", "WebM", "MOV", "avi", "mpg", "mpeg", "TS", "y4m"):
                clip = Path(td) / f"clip.{ext}"
                video_fixture(clip)
                with self.subTest(video_ext=ext):
                    code, display, _, error = self.invoke(["-i", str(clip), "-l", "-s", "2"])
                    self.assertEqual(code, 0, error)
                    instance = display.return_value.__enter__.return_value
                    instance.play_video.assert_called_once_with(clip, loop=True, time_scale=2.0)

    def test_video_shader_cli_dispatch_and_validation(self):
        with tempfile.TemporaryDirectory() as td:
            clip = Path(td) / "clip.mp4"
            video_fixture(clip)
            shader = Path(td) / "retro_tv.glsl"
            shader.write_text("void mainImage(out vec4 c, in vec2 p) { c = texture(iChannel0, p / iResolution.xy); }\n")

            code, display, _, error = self.invoke([
                "-i", str(clip), "-l", "--video-shader", str(shader), "--fxaa",
            ])
            self.assertEqual(code, 0, error)
            instance = display.return_value.__enter__.return_value
            instance.play_video.assert_called_once_with(clip, loop=True, shader=shader, fxaa=True)

            code, display, _, error = self.invoke([
                "-i", str(clip), "--video-shader", str(shader),
                "--bloom", "1.2", "--bloom-threshold", "0.4",
            ])
            self.assertEqual(code, 0, error)
            instance = display.return_value.__enter__.return_value
            instance.play_video.assert_called_once_with(
                clip, loop=False, shader=shader, bloom=1.2, bloom_threshold=0.4,
            )

            code, display, _, error = self.invoke([
                "--file", str(clip), "--video-shader", str(shader),
            ])
            self.assertEqual(code, 0, error)
            instance = display.return_value.__enter__.return_value
            instance.play_video.assert_called_once_with(clip, loop=False, shader=shader)

            # Validation failures before Display() construction
            for bad_args, shader_cap in (
                (["--video-shader", str(shader)], True),
                (["--file", str(shader), "--video-shader", str(shader)], True),
                (["--file", str(clip), "--video-shader", str(clip)], True),
                (["--file", str(clip), "--video-shader", str(Path(td) / "missing.glsl")], True),
                (["--file", str(clip), "--video-shader", str(shader)], False),
            ):
                with self.subTest(bad_args=bad_args, shader_cap=shader_cap):
                    code, display, _, error = self.invoke(bad_args, shader=shader_cap)
                    self.assertEqual(code, 2, error)
                    display.assert_not_called()

    def test_topology_inference_and_pipeline_options(self):
        code, display, _, error = self.invoke([
            "--offscreen", "--frames", "1", "--warmup", "0",
            "-W", "192", "-H", "128",
            "--panel-width", "64", "--panel-height", "64",
            "--bit-depth", "48", "--queue-depth", "8",
            "-d", "3", "--tone-mapping", "aces", "--tone-level", "1.5",
            "--panel-order", "BGR", "--mapping", "mirror-flip",
            "--frame-pause-us", "120", "--camera-mode", "--auto-trim-dark", "--pio-oe",
        ])
        self.assertEqual(code, 0, error)
        config = display.call_args.args[0]
        self.assertEqual((config.chains, config.ports), (3, 2))
        self.assertEqual(config.bit_depth, 48)
        self.assertEqual(config.queue_depth, 8)
        self.assertEqual(config.dither, 3.0)
        self.assertEqual(config.tone_mapping, h.ToneMapping.ACES)
        self.assertEqual(config.tone_level, 1.5)
        self.assertEqual(config.panel_order, h.PanelOrder.BGR)
        self.assertEqual(config.mapping, h.Mapping.MIRROR_FLIP)
        self.assertEqual(config.frame_pause_us, 120)
        self.assertTrue(config.video_record)
        self.assertTrue(config.auto_trim_dark)
        self.assertTrue(config.pio_oe)

        # Panel size order independent
        code, display, _, error = self.invoke([
            "--offscreen", "--frames", "1", "--warmup", "0",
            "--width", "96", "--panel-width", "32", "--height", "32", "--panel-height", "32",
        ])
        self.assertEqual(code, 0, error)
        self.assertEqual((display.call_args.args[0].chains, display.call_args.args[0].ports), (3, 1))

        # Explicit chains/ports skips divisibility check
        code, display, _, error = self.invoke(["--offscreen", "--frames", "1", "--warmup", "0", "-W", "65", "-c", "1"])
        self.assertEqual(code, 0, error)
        self.assertEqual(display.call_args.args[0].chains, 1)

        # Temporal dither + spatial dither allowed on equal-slot
        code, display, _, error = self.invoke([
            "--offscreen", "--frames", "1", "--warmup", "0",
            "--temporal-dither", "-d", "2", "--output-mode", "equal-slot",
        ])
        self.assertEqual(code, 0, error)
        cfg = display.call_args.args[0]
        self.assertTrue(cfg.quant_dither)
        self.assertEqual(cfg.dither, 2.0)

    def test_gpio_topology_and_output_settings(self):
        # Display is mocked: native policy is not implemented in Python.
        code, display, _, error = self.invoke([
            "--gpio", "--frames", "1", "--warmup", "0",
            "--output-mode", "row-major", "-W", "192", "-H", "192",
            "-c", "3", "-p", "3",
        ])
        self.assertEqual(code, 0, error)
        config = display.call_args.args[0]
        self.assertFalse(hasattr(config, "gpio_cpu"))
        self.assertFalse(config.offscreen)
        self.assertEqual(config.brightness, 200)
        self.assertEqual(config.output_mode, h.OutputMode.WEIGHTED_BCM)
        self.assertEqual((config.width, config.height, config.chains, config.ports),
                         (192, 192, 3, 3))

    def test_removed_gpio_cpu_is_unknown_before_display_construction(self):
        for cpu in ("-1", "0", "3"):
            code, display, _, error = self.invoke(["--gpio-cpu", cpu])
            self.assertEqual(code, 2)
            self.assertIn("unrecognized arguments: --gpio-cpu", error)
            display.assert_not_called()

    def test_missing_native_video_support_before_gpio_startup(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "clip.y4m"
            video_fixture(path)
            code, display, _, error = self.invoke([
                "--file", str(path), "--gpio",
            ], video=False)
            self.assertEqual(code, 2)
            self.assertIn("video support is not compiled", error)
            self.assertIn("HUB75_BACKEND=gpu", error)
            display.assert_not_called()

    def test_invalid_arguments_never_construct_display(self):
        cases = [
            (["--file", "/nonexistent/hub75-clip.mp4"], "existing local file"),
            (["--file", "a.mp4", "--demo", "scene"], "--demo cannot be combined with --file"),
            (["--width", "-1"], "--width"),
            (["--dump-rgba", ""], "--dump-rgba"),
            (["--brightness", "-1"], "--brightness"),
            (["--brightness", "255"], "--brightness"),
            (["--brightness", "bad"], "--brightness"),
            (["--gpio-cpu", "-2"], "--gpio-cpu"),
            (["--gpio-cpu", "invalid"], "--gpio-cpu"),
            # Removed legacy flags rejected
            (["--video", "a.mp4"], "unrecognized"),
            (["--mode", "video"], "unrecognized"),
            (["--video-record"], "unrecognized"),
            (["--quant-dither"], "unrecognized"),
            (["-q"], "unrecognized"),
            (["--shader-aa", "fxaa"], "unrecognized"),
            (["--text-message", "Hi"], "unrecognized"),
            (["-e", "Hi"], "unrecognized"),
            (["--scene"], "unrecognized"),
            (["--upload"], "unrecognized"),
            (["--dump", "out.rgba"], "unrecognized"),
            (["--output-mode", "bcm"], "invalid choice"),
            (["--output-mode", "weighted-bcm"], "invalid choice"),
            # Topology divisibility
            (["--width", "65"], "multiples of panel size"),
            (["--height", "50"], "multiples of panel size"),
            # Dither & weighted-only option validation
            (["--temporal-dither"], "requires --output-mode equal-slot"),
            (["--temporal-dither", "--output-mode", "row-major"], "requires --output-mode equal-slot"),
            (["--output-mode", "equal-slot", "--pio-oe"], "--pio-oe requires a weighted"),
            (["--output-mode", "equal-slot", "--camera-mode"], "--camera-mode requires a weighted"),
            (["--output-mode", "equal-slot", "--auto-trim-dark"], "--auto-trim-dark requires a weighted"),
            (["--dither", "-1"], "--dither"),
            (["--dither", "11"], "--dither"),
            (["-d", "0.5"], "--dither"),
            (["--dither", "nan"], "--dither"),
            (["--frame-pause-us", "50001"], "--frame-pause-us"),
            # Media / fxaa / speed / demo conflicts
            (["--file", ""], "unsupported file type"),
            (["--file", "clip.txt"], "unsupported file type"),
            (["--file", "clip.png"], "unsupported file type"),
            (["--file", "directory.glsl/clip"], "unsupported file type"),
            (["--file", "directory.mp4/"], "unsupported file type"),
            (["--fxaa"], "--fxaa"),
            (["--file", "unused.mp4", "--fxaa"], "--fxaa"),
            (["--bloom", "0.5"], "--bloom"),
            (["--file", "unused.mp4", "--bloom", "0.5"], "--bloom"),
            (["--file", "unused.glsl", "--bloom", "-0.1"], "--bloom"),
            (["--file", "unused.glsl", "--bloom", "4.1"], "--bloom"),
            (["--file", "unused.glsl", "--bloom", "nan"], "--bloom"),
            (["--file", "unused.glsl", "--bloom", "inf"], "--bloom"),
            (["--file", "unused.glsl", "--bloom-threshold", "0.5"], "--bloom-threshold"),
            (["--file", "unused.glsl", "--bloom", "0", "--bloom-threshold", "0.5"], "--bloom-threshold"),
            (["--file", "unused.glsl", "--bloom", "0.5", "--bloom-threshold", "-0.1"], "--bloom-threshold"),
            (["--file", "unused.glsl", "--bloom", "0.5", "--bloom-threshold", "1.1"], "--bloom-threshold"),
            (["--file", "unused.glsl", "--bloom", "0.5", "--bloom-threshold", "nan"], "--bloom-threshold"),
            (["--speed", "0.5"], "--speed requires --file"),
            (["--speed", "0", "--file", "unused.glsl"], "--speed"),
            (["--speed", "-1", "--file", "unused.glsl"], "--speed"),
            (["--speed", "0.0001", "--file", "unused.glsl"], "--speed"),
            (["--speed", "100.1", "--file", "unused.glsl"], "--speed"),
            (["--speed", "nan", "--file", "unused.glsl"], "--speed"),
            (["--speed", "inf", "--file", "unused.glsl"], "--speed"),
            (["--demo", "upload", "--retained"], "--demo upload cannot be combined"),
            (["--demo", "upload", "--file", "unused.glsl"], "--demo cannot be combined"),
            (["--shadows"], "--shadows requires --demo scene"),
            # Seconds / frames
            (["--seconds", "0"], "--seconds"),
            (["--seconds", "-2"], "--seconds"),
            (["--seconds", "nope"], "--seconds"),
            (["--seconds", "nan"], "--seconds"),
            (["--frames", "0"], "--frames"),
            # Text argument validation
            (["--text-size", "0"], "--text-size"),
            (["--text-size", "-1"], "--text-size"),
            (["--text-size", "257"], "--text-size"),
            (["--text-size", "nan"], "--text-size"),
            (["--text-position", "2"], "--text-position"),
            (["--text-position", "2:3:4"], "--text-position"),
            (["--text-position", "nan:0"], "--text-position"),
            (["--text-direction", "2:0"], "--text-direction"),
            (["--text-direction", "0"], "--text-direction"),
            (["--text-speed", "nan"], "--text-speed"),
            (["--text-speed", "inf"], "--text-speed"),
            (["--text-weight", "0"], "--text-weight"),
            (["--text-weight", "5"], "--text-weight"),
            (["--text-color", "fff"], "--text-color"),
            (["--text-color", "gg0000"], "--text-color"),
            (["--text-outline-color", "bad"], "--text-outline-color"),
            (["--text-outline-width", "-1"], "--text-outline-width"),
            (["--text-outline-width", "1.1"], "--text-outline-width"),
            (["--text-tracking", "257"], "--text-tracking"),
            (["--text-sine", "2:3"], "--text-sine"),
            (["--text-sine", "101:2:1"], "--text-sine"),
            (["--text-sine", "2:4097:1"], "--text-sine"),
            (["--text-style", ":::::extra"], "--text-style"),
            (["--text-style", ":0"], "--text-style"),
            (["--text-style", "::bad"], "--text-style"),
            (["--text-style", "::::2"], "--text-style"),
            (["--font", ""], "--font"),
        ]
        for args, message in cases:
            with self.subTest(args=args):
                code, display, _, error = self.invoke(args)
                self.assertEqual(code, 2, error)
                self.assertIn(message, error)
                display.assert_not_called()

    def test_two_tier_help_describes_controls(self):
        for flag in ("-h", "--help"):
            with self.subTest(flag=flag):
                code, display, output, _ = self.invoke([flag])
                self.assertEqual(code, 0)
                for option in (
                    "-W, --width", "-H, --height", "-f, --fps", "-b, --brightness",
                    "-i, --file", "-l, --loop", "-s, --speed", "--fxaa", "--bloom",
                    "--bloom-threshold",
                    "-t, --text", "--font", "--offscreen", "--gpio",
                    "-v, --verbose", "--help-all", "CPU3", "Examples:",
                ):
                    self.assertIn(option, output)
                for advanced in (
                    "--pwm-lsb-ns", "--frame-pause-us", "--pio-oe", "--camera-mode",
                    "--auto-trim-dark", "--temporal-dither", "--tone-mapping", "--text-sine",
                ):
                    self.assertNotIn(advanced, output)
                self.assertNotIn("--gpio-cpu", output)
                display.assert_not_called()

        code, display, full, _ = self.invoke(["--help-all"])
        self.assertEqual(code, 0)
        for option in (
            "--output-mode", "plane-major", "row-major", "equal-slot",
            "--pwm-bits", "--pwm-lsb-ns", "--camera-mode", "--auto-trim-dark",
            "--pio-oe", "--frame-pause-us", "--no-rt", "--dither", "--temporal-dither",
            "--tone-mapping", "--panel-order", "--mapping", "--preserve-aspect",
            "--video-shader", "--demo", "-o, --dump-rgba", "-n, --frames",
            "--text-style", "--text-sine", "--text-tracking", "CPU3",
        ):
            self.assertIn(option, full)
        for removed in ("--gpio-cpu", "--video-record", "--quant-dither", "--shader-aa",
                        "--text-message"):
            self.assertNotIn(removed, full)
        display.assert_not_called()

    def test_doctor_preflight_is_readonly_and_does_not_open_display(self):
        code, display, output, error = self.invoke(["--doctor"])
        self.assertEqual(code, 0, error)
        for item in ("HUB75 Python Runtime Doctor", "Capabilities:", "Platform:",
                     "CPU3 isolation:", "Device /dev/gpiomem0", "Device /dev/pio0",
                     "Real-time scanner:"):
            self.assertIn(item, output)
        display.assert_not_called()


class DemoOffscreenIntegration(unittest.TestCase):
    def render_dump(self, *args: str, input: str | None = None, cwd: Path | None = None) -> bytes:
        with tempfile.TemporaryDirectory() as td:
            dump = Path(td) / "frame.rgba"
            result = _cli_subprocess(
                ["--offscreen", "-W", "128", "-H", "64", "--warmup", "0",
                 "-n", "3", "-o", str(dump), *args],
                input=input, cwd=cwd,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            data = dump.read_bytes()
            self.assertEqual(len(data), 128 * 64 * 4)
            return data

    def test_nonverbose_stays_quiet_on_stderr(self):
        result = _cli_subprocess(["--offscreen", "--frames", "2", "--warmup", "0"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        self.assertIn("'scanned': 0", result.stdout)

    def test_forever_and_minus_one_run_until_sigint(self):
        for extra in ((), ("--seconds", "-1"), ("--seconds", "forever")):
            with self.subTest(seconds=extra):
                process = subprocess.Popen(
                    [sys.executable, "-X", "faulthandler", "-m", "hub75gpu",
                     "--offscreen", *extra],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                )
                try:
                    time.sleep(0.35)
                    self.assertIsNone(process.poll())
                    process.send_signal(signal.SIGINT)
                    _, stderr = process.communicate(timeout=10)
                    self.assertEqual(process.returncode, 0, stderr)
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.communicate()

    def test_verbose_redirected_dashboard_and_auto_trim(self):
        result = _cli_subprocess([
            "--offscreen", "--verbose", "--seconds", "0.7", "--warmup", "0", "--retained",
        ])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("\x1b", result.stderr)
        self.assertGreaterEqual(result.stderr.count("HUB75  /  LIVE RUNTIME"), 1)
        for metric in (
            "Content FPS", "target 60", "Panel refresh     n/a",
            "CPU", "2s avg; 100% = 1 core", "RSS", "Input queue", "Latency avg",
            "Stage ms/frame", "Totals:", "weighted-bcm (plane-major)",
            "curve CIE", "UI 500 ms", "Brightness 200/254", "playback speed 1x",
            "Dither temporal n/a  |  spatial 0 (offscreen: not applied)",
        ):
            self.assertIn(metric, result.stderr)

        trimmed = _cli_subprocess([
            "--offscreen", "--width", "192", "--height", "192", "--pwm-bits", "11",
            "--brightness", "64", "--auto-trim-dark", "--verbose",
            "--warmup", "0", "--frames", "1",
        ])
        self.assertEqual(trimmed.returncode, 0, trimmed.stderr)
        self.assertIn("active bits 8/11", trimmed.stderr)

        untrimmed = _cli_subprocess([
            "--offscreen", "--width", "192", "--height", "192", "--pwm-bits", "11",
            "--brightness", "64", "--verbose", "--warmup", "0", "--frames", "1",
        ])
        self.assertEqual(untrimmed.returncode, 0, untrimmed.stderr)
        self.assertIn("active bits 11/11", untrimmed.stderr)

    def _check_pty_dashboard(self, width: int, height: int, *, no_color: bool = False) -> None:
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", height, width, 0, 0))
        env = {
            **os.environ,
            "TERM": "xterm-256color",
            "NO_COLOR": "1" if no_color else "",
            "COLORTERM": "truecolor",
        }
        process = subprocess.Popen(
            [sys.executable, "-X", "faulthandler", "-m", "hub75gpu",
             "--offscreen", "-v", "--retained", "--seconds", "forever"],
            stdout=subprocess.PIPE, stderr=slave, text=True, env=env,
        )
        os.close(slave)
        chunks: list[bytes] = []

        def read_terminal() -> None:
            while True:
                try:
                    chunk = os.read(master, 65536)
                except OSError:
                    break
                if not chunk:
                    break
                chunks.append(chunk)

        reader = threading.Thread(target=read_terminal, daemon=True)
        reader.start()
        try:
            time.sleep(0.8)
            process.send_signal(signal.SIGINT)
            _, _ = process.communicate(timeout=10)
            self.assertEqual(process.returncode, 0)
            reader.join(timeout=2)
            self.assertFalse(reader.is_alive())
            screen = b"".join(chunks).decode()
            self.assertIn("\x1b[?1049h\x1b[?25l", screen)
            self.assertIn("\x1b[H\x1b[2K", screen)
            self.assertTrue(screen.endswith("\x1b[?25h\x1b[?1049l"))
            self.assertIn("Content FPS", screen)
            if no_color:
                self.assertNotRegex(screen, r"\x1b\[[0-9;]*m")
            else:
                self.assertIn("\x1b[0;1;36mHUB75", screen)
                self.assertIn("\x1b[0;94mRUNNING", screen)
                self.assertIn("Content FPS \x1b[0;94m", screen)
                self.assertIn("\x1b[0m", screen)
                self.assertNotIn("38;5;", screen)
                self.assertNotIn("38;2;", screen)
            for snapshot in screen.split("\x1b[H")[1:]:
                plain = re.sub(r"\x1b\[[?0-9;]*[A-Za-z]", "", snapshot)
                self.assertTrue(all(len(row) < width for row in plain.splitlines()))
                self.assertLessEqual(len(plain.splitlines()), height - 1)
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()
            reader.join(timeout=2)
            os.close(master)

    def test_verbose_pty_restore_no_color_and_narrow_clipping(self):
        self._check_pty_dashboard(100, 18, no_color=False)
        self._check_pty_dashboard(100, 18, no_color=True)
        self._check_pty_dashboard(40, 8, no_color=False)

    @unittest.skipUnless(h.capabilities().get("text"), "build has no PNG/SDF font loader")
    def test_text_options_aliases_and_compositing_over_cpu_backgrounds(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            font_dir = root / "assets" / "testfont"
            font_fixture(font_dir)

            # Long vs short aliases + bare font name in --text-style
            long_img = self.render_dump(
                "--font", str(font_dir), "--text", "Hello",
                "--text-size", "24", "--text-y", "8", "--text-speed", "0",
                "--text-style", ":1.2:80ff80:004080:0.1",
                "--text-sine", "2:4:0",
                cwd=root,
            )
            short_img = self.render_dump(
                "-t", "Hello", "--text-size", "24", "--text-y", "8", "--text-speed", "0",
                "--text-style", "testfont:1.2:80ff80:004080:0.1", "--text-sine", "2:4:0",
                cwd=root,
            )
            individual_img = self.render_dump(
                "--font", str(font_dir), "--text", "Hello", "--text-size", "24",
                "--text-position", "2:8", "--text-speed", "0",
                "--text-color", "#80ff80ff", "--text-weight", "1.2",
                "--text-outline-color", "004080", "--text-outline-width", "0.1",
                "--text-sine", "2:4:0",
                cwd=root,
            )
            self.assertEqual(long_img, short_img)
            self.assertEqual(long_img, individual_img)
            # Standalone text uses black background
            self.assertEqual(long_img[-4:], bytes([0, 0, 0, 255]))

            # Composable overlay over CPU backgrounds (lines, retained, scene, upload)
            for bg in (("--lines", "12"), ("--lines", "12", "--retained"),
                       ("--demo", "lines"), ("--demo", "lines", "--retained"),
                       ("--demo", "scene"), ("--demo", "upload")):
                with self.subTest(background=bg):
                    plain = self.render_dump(*bg, cwd=root)
                    over = self.render_dump(
                        *bg, "--font", str(font_dir), "-t", "Hello", "--text-speed", "0",
                        "--text-color", "00ff00", "--text-outline-width", "0",
                        cwd=root,
                    )
                    changed = sum(
                        plain[i:i + 4] != over[i:i + 4]
                        for i in range(0, len(plain), 4)
                    )
                    self.assertGreater(changed, 20)
                    self.assertLess(changed, 128 * 64 // 2)
                    self.assertEqual(plain[-4:], over[-4:])

            # Motion + wrapping vs --text-no-wrap
            motion = ("--font", str(font_dir), "-t", "Hi", "--text-outline-width", "0",
                      "--text-color", "00ff00", "--text-position", "110:2",
                      "--text-direction", "1:0", "--text-speed", "6000")
            unwrapped = self.render_dump(*motion, "--text-no-wrap", cwd=root)
            self.assertFalse(any(unwrapped[1::4]))
            self.assertTrue(any(self.render_dump(*motion, cwd=root)[1::4]))

    @unittest.skipUnless(h.capabilities().get("text"), "build has no PNG/SDF font loader")
    def test_stdin_text_streaming_eof_errors_and_nonblocking_shutdown(self):
        with tempfile.TemporaryDirectory() as td:
            font_dir = Path(td) / "font"
            font_fixture(font_dir)

            expected = self.render_dump("--font", str(font_dir), "-t", "Hello ", "--text-speed", "0")
            for mode in ((), ("--retained",)):
                with self.subTest(mode=mode):
                    data = self.render_dump(
                        "--font", str(font_dir), "-t", "-", "--text-speed", "0", *mode,
                        input="Ignored\n\nHello\n",
                    )
                    self.assertEqual(data, expected)
                    eof_data = self.render_dump(
                        "--font", str(font_dir), "-t", "-", "--text-speed", "0", *mode,
                        input="Hello ",
                    )
                    self.assertEqual(eof_data, expected)

            # Overlong and NUL-containing stdin records fail cleanly with code 1
            for bad in ("x" * 65536, "hello\0world"):
                res = _cli_subprocess(
                    ["--offscreen", "--font", str(font_dir), "-t", "-", "--retained",
                     "-n", "10", "--warmup", "0"],
                    input=bad,
                )
                self.assertEqual(res.returncode, 1, res.stderr)
                self.assertIn("stdin text record", res.stderr)

            # Partial record does not block SIGINT shutdown
            process = subprocess.Popen(
                [sys.executable, "-X", "faulthandler", "-m", "hub75gpu",
                 "--offscreen", "--font", str(font_dir), "-t", "-", "--retained", "--seconds", "forever"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            try:
                assert process.stdin is not None
                process.stdin.write("partial record")
                process.stdin.flush()
                time.sleep(0.3)
                process.send_signal(signal.SIGINT)
                _, stderr = process.communicate(timeout=5)
                self.assertEqual(process.returncode, 0, stderr)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()

    @unittest.skipUnless(h.capabilities().get("text") and h.capabilities().get("video"),
                         "FFmpeg and PNG/SDF text build required")
    def test_text_overlay_preserves_video_background(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            font_dir = root / "font"
            font_fixture(font_dir)
            video = root / "clip.mp4"
            red_video_fixture(video)
            plain = self.render_dump("--file", str(video))
            text = self.render_dump(
                "--file", str(video), "--font", str(font_dir), "-t", "Hello", "--text-speed", "0",
                "--text-outline-width", "0", "--text-color", "00ff00",
            )
            changed = sum(plain[i:i + 4] != text[i:i + 4] for i in range(0, len(plain), 4))
            self.assertGreater(changed, 20)
            self.assertLess(changed, 128 * 64 // 2)
            offset = (60 * 128 + 64) * 4
            self.assertGreater(plain[offset], 200)
            self.assertEqual(plain[offset:offset + 4], text[offset:offset + 4])

    @unittest.skipUnless(
        os.environ.get("HUB75_TEST_GPU") == "1" and h.capabilities().get("shader") and h.capabilities().get("text"),
        "set HUB75_TEST_GPU=1 with GPU/text build for EGL CLI shader test",
    )
    def test_shader_fxaa_and_text_overlay_preserves_shader_background(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            font_dir = root / "font"
            font_fixture(font_dir)
            shader = root / "solid.glsl"
            shader.write_text("void mainImage(out vec4 c, in vec2 p) { c = vec4(1, 0, 0, 1); }\n")
            args = (
                "--file", str(shader), "--font", str(font_dir), "-t", "Hello", "--text-speed", "0",
                "--text-color", "00ff00", "--text-outline-width", "0",
            )
            plain = self.render_dump(*args)
            self.assertEqual(plain[-4:], bytes([255, 0, 0, 255]))
            self.assertTrue(any(plain[i + 1] > 100 for i in range(0, len(plain), 4)))
            self.assertEqual(plain, self.render_dump(*args, "--fxaa"))


@unittest.skipUnless(h.capabilities()["video"], "FFmpeg-enabled build required")
class DemoNativeVideo(unittest.TestCase):
    def test_multiframe_video_in_both_output_modes_offscreen(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "clip.y4m"
            video_fixture(path)
            for mode in ("plane-major", "row-major", "equal-slot"):
                with self.subTest(output_mode=mode):
                    output = Path(td) / f"{mode}.rgba"
                    result = _cli_subprocess([
                        "--offscreen", "-i", str(path), "-l", "--seconds", "0.35", "-f", "10",
                        "-W", "16", "-H", "16", "-c", "1", "-p", "1",
                        "--preserve-aspect", "--output-mode", mode,
                        "-b", "64", "-o", str(output),
                    ])
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    submitted = re.search(r"'submitted': (\d+)", result.stdout)
                    self.assertIsNotNone(submitted, result.stdout)
                    self.assertGreaterEqual(int(submitted.group(1)), 2)
                    self.assertIn("'scanned': 0", result.stdout)  # never opened GPIO
                    pixels = output.read_bytes()
                    self.assertEqual(len(pixels), 16 * 16 * 4)
                    self.assertEqual(pixels[3::4], bytes((255,)) * 256)
                    self.assertEqual(pixels[:16 * 4], bytes((0, 0, 0, 255)) * 16)
                    center = (8 * 16 + 8) * 4
                    self.assertGreater(pixels[center], 0)
                    self.assertEqual(pixels[center], pixels[center + 1])
                    self.assertEqual(pixels[center], pixels[center + 2])


if __name__ == "__main__":
    unittest.main()
