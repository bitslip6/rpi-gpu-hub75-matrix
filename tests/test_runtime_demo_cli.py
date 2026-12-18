"""Offscreen CLI regressions. Build first with `make example-runtime`."""
import fcntl
import json
import os
import pty
import re
import signal
import struct
import termios
import threading
import tempfile
import subprocess
import time
import unittest
from pathlib import Path

BINARY = Path(__file__).resolve().parents[1] / "build/release/example_runtime"
OFFSCREEN_CMD = [str(BINARY), "--offscreen"]


class RuntimeDemoCLI(unittest.TestCase):
    def run_demo(self, *args, input=None):
        return subprocess.run([*OFFSCREEN_CMD, *args], input=input,
                              capture_output=True, text=True, timeout=10)

    def render_dump(self, *args, input=None):
        with tempfile.TemporaryDirectory() as directory:
            dump = Path(directory) / "frame.rgba"
            result = self.run_demo("--width", "128", "--height", "64", "--warmup", "0",
                                   "--frames", "3", "--dump-rgba", str(dump), *args, input=input)
            self.assertEqual(result.returncode, 0, result.stderr)
            data = dump.read_bytes()
            self.assertEqual(len(data), 128 * 64 * 4)
            return data

    def test_fxaa_rejects_nonshader_input(self):
        for args in (("--fxaa",), ("--file", "unused.mp4", "--fxaa")):
            with self.subTest(args=args):
                result = self.run_demo(*args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("--fxaa", result.stderr)

    def test_video_shader_rejects_invalid_arguments(self):
        for args in (
            ("--video-shader",),
            ("--video-shader", "--loop"),
            ("--video-shader", "not_a_shader.mp4"),
            ("--video-shader", "shaders/retro_tv.glsl"),
            ("--file", "shaders/retro_tv.glsl", "--video-shader", "shaders/retro_tv.glsl"),
        ):
            with self.subTest(args=args):
                result = self.run_demo(*args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("--video-shader", result.stderr)

    @unittest.skipUnless(os.environ.get("H75_TEST_GPU") == "1", "set H75_TEST_GPU=1 for EGL tests")
    def test_video_shader_transforms_and_keeps_upright_orientation(self):
        with tempfile.TemporaryDirectory() as directory:
            # 16x16 YUV4MPEG2 split horizontally: top half red, bottom half blue
            video = Path(directory) / "split.mp4"
            y_plane = bytes([81]) * (16 * 8) + bytes([41]) * (16 * 8)
            u_plane = bytes([90]) * (8 * 4) + bytes([240]) * (8 * 4)
            v_plane = bytes([240]) * (8 * 4) + bytes([110]) * (8 * 4)
            video.write_bytes(
                b"YUV4MPEG2 W16 H16 F30:1 Ip A1:1 C420jpeg\n"
                + (b"FRAME\n" + y_plane + u_plane + v_plane) * 6
            )
            passthrough = Path(directory) / "pass.glsl"
            passthrough.write_text(
                "void mainImage(out vec4 c, in vec2 p) {\n"
                "    c = texture(iChannel0, p / iResolution.xy);\n"
                "}\n"
            )
            out = self.render_dump("--file", str(video), "--video-shader", str(passthrough))
            # Top row center must be red; bottom row center must be blue.
            top_px = out[(4 * 128 + 64) * 4:(4 * 128 + 64) * 4 + 4]
            bot_px = out[(60 * 128 + 64) * 4:(60 * 128 + 64) * 4 + 4]
            self.assertGreater(top_px[0], 180)
            self.assertLess(top_px[2], 60)
            self.assertGreater(bot_px[2], 180)
            self.assertLess(bot_px[0], 60)

            # Retro TV shader at 192x192 with FXAA must compile and render cleanly.
            retro = Path(__file__).resolve().parents[1] / "shaders" / "retro_tv.glsl"
            dump = Path(directory) / "retro.rgba"
            result = self.run_demo(
                "--width", "192", "--height", "192", "--warmup", "0", "--frames", "3",
                "--file", str(video), "--video-shader", str(retro), "--fxaa",
                "--dump-rgba", str(dump),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            retro_data = dump.read_bytes()
            self.assertEqual(len(retro_data), 192 * 192 * 4)
            # Corner outside curved CRT tube is dark bezel; center stays lit.
            self.assertLess(max(retro_data[:3]), 40)
            center_off = (96 * 192 + 96) * 4
            self.assertGreater(max(retro_data[center_off:center_off + 3]), 80)

    @unittest.skipUnless(os.environ.get("H75_TEST_GPU") == "1", "set H75_TEST_GPU=1 for EGL tests")
    def test_shader_fxaa_smooths_diagonal_at_native_resolution(self):
        with tempfile.TemporaryDirectory() as directory:
            shader = Path(directory) / "diagonal.glsl"
            shader.write_text("void mainImage(out vec4 c, in vec2 p) {\n"
                              "    vec2 pixel = p / iResolution.xy * vec2(128, 64);\n"
                              "    float edge = step(8.0 + 0.37 * pixel.x, pixel.y);\n"
                              "    c = vec4(vec3(edge), pixel.y < 32.0 ? 0.25 : 0.75);\n"
                              "}\n")
            args = ("--file", str(shader))
            off = self.render_dump(*args)
            aa = self.render_dump(*args, "--fxaa")
            self.assertEqual(set(off[0::4]), {0, 255})
            self.assertTrue(any(0 < red < 255 for red in aa[0::4]))
            # Flat regions and alpha stay unchanged; the top row is still white
            # after the runtime's normal bottom-up to top-down readback flip.
            row = 128 * 4
            self.assertEqual(aa[:row], bytes([255, 255, 255, 191]) * 128)
            self.assertEqual(aa[-row:], bytes([0, 0, 0, 64]) * 128)
            self.assertEqual(aa[3::4], off[3::4])

    @unittest.skipUnless(os.environ.get("H75_TEST_GPU") == "1", "set H75_TEST_GPU=1 for EGL tests")
    def test_shader_noise_lut_channel0_alignment_and_z_continuity(self):
        lut = Path(__file__).resolve().parents[1] / "assets" / "noise_lut_256.png"
        self.assertTrue(lut.is_file(), f"missing shared LUT: {lut}")
        with tempfile.TemporaryDirectory() as directory:
            shader = Path(directory) / "lut_probe.glsl"
            (Path(directory) / "lut_probe.channel0").symlink_to(lut)
            shader.write_text(
                "vec2 noise3D_2(vec3 x) {\n"
                "    vec3 p = floor(x);\n"
                "    vec3 f = fract(x);\n"
                "    f = f * f * (3.0 - 2.0 * f);\n"
                "    vec2 uv = (p.xy + vec2(37.0, 17.0) * p.z) + f.xy;\n"
                "    vec4 t = textureLod(iChannel0, (uv + 0.5) * (1.0 / 256.0), 0.0);\n"
                "    return mix(t.ga, t.rb, f.z);\n"
                "}\n"
                "void mainImage(out vec4 c, in vec2 fc) {\n"
                "    vec2 p = fc * 0.17 + vec2(254.6, 254.9);\n"
                "    float z = fc.y < 32.0 ? 1.0 : 256.0;\n"
                "    vec2 diff = abs(noise3D_2(vec3(p, z - 0.001)) - noise3D_2(vec3(p, z + 0.001))) * 20.0;\n"
                "    float res_ok = (iChannelResolution[0].x == 256.0 && iChannelResolution[0].y == 256.0) ? 1.0 : 0.0;\n"
                "    c = vec4(diff, res_ok, 1.0);\n"
                "}\n"
            )
            data = self.render_dump("--file", str(shader))
            self.assertEqual(max(data[0::4]), 0)
            self.assertEqual(max(data[1::4]), 0)
            self.assertEqual(min(data[2::4]), 255)

    @unittest.skipUnless(os.environ.get("H75_TEST_GPU") == "1", "set H75_TEST_GPU=1 for EGL tests")
    def test_shader_gyroid_lut_channel0_seamless_periodicity(self):
        lut = Path(__file__).resolve().parents[1] / "assets" / "gyroid_lut_1024x32.png"
        self.assertTrue(lut.is_file(), f"missing gyroid LUT: {lut}")
        with tempfile.TemporaryDirectory() as directory:
            shader = Path(directory) / "gyroid_probe.glsl"
            (Path(directory) / "gyroid_probe.channel0").symlink_to(lut)
            shader.write_text(
                "vec2 sampleGyroid2(vec3 p) {\n"
                "    float z = fract(p.z) * 32.0;\n"
                "    float iz = floor(z);\n"
                "    vec2 uv = vec2(\n"
                "        iz * (32.0 / 1024.0) + fract(p.x) * (30.0 / 1024.0) + (1.5 / 1024.0),\n"
                "        p.y + (0.5 / 32.0)\n"
                "    );\n"
                "    vec4 t = textureLod(iChannel0, uv, 0.0);\n"
                "    return mix(t.rb, t.ga, z - iz);\n"
                "}\n"
                "void mainImage(out vec4 c, in vec2 fc) {\n"
                "    vec2 ab = fc / iResolution.xy;\n"
                "    vec2 exact = abs(sampleGyroid2(vec3(0.0, ab.x, ab.y)) - sampleGyroid2(vec3(1.0, ab.x, ab.y)))\n"
                "               + abs(sampleGyroid2(vec3(ab.x, 0.0, ab.y)) - sampleGyroid2(vec3(ab.x, 1.0, ab.y)))\n"
                "               + abs(sampleGyroid2(vec3(ab.x, ab.y, 0.0)) - sampleGyroid2(vec3(ab.x, ab.y, 1.0)));\n"
                "    vec2 dx = abs(sampleGyroid2(vec3(0.99999, ab.x, ab.y)) - sampleGyroid2(vec3(1.00001, ab.x, ab.y)));\n"
                "    vec2 dy = abs(sampleGyroid2(vec3(ab.x, 0.99999, ab.y)) - sampleGyroid2(vec3(ab.x, 1.00001, ab.y)));\n"
                "    vec2 dz = abs(sampleGyroid2(vec3(ab.x, ab.y, 0.99999)) - sampleGyroid2(vec3(ab.x, ab.y, 1.00001)));\n"
                "    vec2 cont = max(max(dx, dy), dz) * 20.0;\n"
                "    float res_ok = (iChannelResolution[0].x == 1024.0 && iChannelResolution[0].y == 32.0) ? 1.0 : 0.0;\n"
                "    c = vec4(max(exact.x, exact.y) * 20.0, max(cont.x, cont.y), res_ok, 1.0);\n"
                "}\n"
            )
            data = self.render_dump("--file", str(shader))
            self.assertEqual(max(data[0::4]), 0)
            self.assertLessEqual(max(data[1::4]), 8)
            self.assertEqual(min(data[2::4]), 255)

    def test_text_demo_and_configurable_message(self):
        demo = self.render_dump("--font", "assets/roboto", "--text-speed", "0")
        custom = self.render_dump("--text", "Hello", "--text-speed", "0")
        self.assertTrue(any(demo[i] for i in range(len(demo)) if i % 4 != 3))
        self.assertNotEqual(demo, custom)
        # Standalone text uses a black background.
        self.assertEqual(custom[-4:], bytes([0, 0, 0, 255]))

    def test_text_options_and_short_alias(self):
        long = self.render_dump("--font", "assets/roboto", "--text", "Hello",
                                "--text-size", "24", "--text-y", "8", "--text-speed", "0",
                                "--text-style", ":1.2:80ff80:004080:0.1",
                                "--text-sine", "2:4:0")
        short = self.render_dump("-t", "Hello", "--text-size=24", "--text-y=8", "--text-speed=0",
                                 "--text-style", "roboto:1.2:80ff80:004080:0.1",
                                 "--text-sine", "2:4:0")
        self.assertEqual(long, short)
        individual = self.render_dump("--text=Hello", "--text-size", "24",
                                      "--text-position", "2:8", "--text-speed", "0",
                                      "--text-color", "#80ff80ff", "--text-weight", "1.2",
                                      "--text-outline-color", "004080",
                                      "--text-outline-width", "0.1", "--text-sine", "2:4:0")
        self.assertEqual(long, individual)

    def test_text_composited_after_cpu_backgrounds(self):
        for background in (("--demo", "upload"), ("--lines", "12"),
                           ("--demo", "lines", "--lines", "12"),
                           ("--lines", "12", "--retained"), ("--demo", "scene")):
            with self.subTest(background=background):
                plain = self.render_dump(*background)
                text = self.render_dump(*background, "-t", "Hello", "--text-speed", "0",
                                        "--text-color", "00ff00", "--text-outline-width", "0")
                changed = sum(plain[i:i+4] != text[i:i+4] for i in range(0, len(plain), 4))
                self.assertGreater(changed, 20)
                self.assertLess(changed, 128 * 64 // 2)
                self.assertEqual(plain[-4:], text[-4:])
                transparent = self.render_dump(*background, "-t", "Hello", "--text-speed", "0",
                                               "--text-color", "00ff0000",
                                               "--text-outline-width", "0")
                self.assertEqual(plain, transparent)

    def test_retained_and_manual_text_match(self):
        options = ("-t", "Hello", "--text-speed", "0", "--text-direction", "0:0",
                   "--text-no-wrap", "--text-tracking", "1.5", "--text-sine", "2:3:0")
        self.assertEqual(self.render_dump(*options), self.render_dump(*options, "--retained"))
        plain = self.render_dump("-t", "Hello", "--text-speed", "0")
        for effect in (("--text-position", "20:20"), ("--text-tracking", "2"),
                       ("--text-sine", "2:5:0")):
            self.assertNotEqual(plain, self.render_dump("-t", "Hello", "--text-speed", "0", *effect))

    def test_text_opacity_motion_and_wrapping(self):
        options = ("-t", "Hi", "--text-outline-width", "0")
        opaque = self.render_dump(*options, "--text-speed", "0", "--text-color", "00ff00")
        translucent = self.render_dump(*options, "--text-speed", "0", "--text-color", "00ff0080")
        self.assertGreater(max(opaque[1::4]), 200)
        self.assertGreater(max(translucent[1::4]), 80)
        self.assertLessEqual(max(translucent[1::4]), 128)
        # At frame 3, rightward motion has moved the text completely offscreen.
        motion = (*options, "--text-position", "110:2", "--text-direction", "1:0",
                  "--text-speed", "6000")
        unwrapped = self.render_dump(*motion, "--text-no-wrap")
        self.assertFalse(any(unwrapped[1::4]))
        self.assertTrue(any(self.render_dump(*motion)[1::4]))

    def test_text_overlay_preserves_video_background(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.mp4"
            frame = b"FRAME\n" + bytes([81]) * 256 + bytes([90]) * 64 + bytes([240]) * 64
            video.write_bytes(b"YUV4MPEG2 W16 H16 F30:1 Ip A1:1 C420jpeg\n" + frame * 6)
            plain = self.render_dump("--file", str(video))
            text = self.render_dump("--file", str(video), "-t", "Hello", "--text-speed", "0",
                                    "--text-outline-width", "0", "--text-color", "00ff00")
            changed = sum(plain[i:i+4] != text[i:i+4] for i in range(0, len(plain), 4))
            self.assertGreater(changed, 20)
            self.assertLess(changed, 128 * 64 // 2)
            # Bottom center is video content, not letterboxing. CLEAR in the
            # overlay list would turn this red pixel black.
            offset = (60 * 128 + 64) * 4
            self.assertGreater(plain[offset], 200)
            self.assertEqual(plain[offset:offset+4], text[offset:offset+4])

    @unittest.skipUnless(os.environ.get("H75_TEST_GPU") == "1", "set H75_TEST_GPU=1 for EGL tests")
    def test_text_overlay_preserves_shader_background(self):
        with tempfile.TemporaryDirectory() as directory:
            shader = Path(directory) / "solid.glsl"
            shader.write_text("void mainImage(out vec4 c, in vec2 p) { c=vec4(1,0,0,1); }\n")
            args = ("--file", str(shader), "-t", "Hello", "--text-speed", "0",
                    "--text-color", "00ff00", "--text-outline-width", "0")
            data = self.render_dump(*args)
            self.assertEqual(data[-4:], bytes([255, 0, 0, 255]))
            self.assertTrue(any(data[i+1] > 100 for i in range(0, len(data), 4)))
            self.assertEqual(data, self.render_dump(*args, "--fxaa"))

    def test_invalid_text_options(self):
        invalid = {
            "--text-size": ("0", "-1", "257", "nan", "inf", "bad"),
            "--text-position": ("2", "2:3:4", "nan:0", "0:inf"),
            "--text-direction": ("2:0", "0", "nan:0"),
            "--text-speed": ("nan", "inf", "-inf", "1e100", "bad"),
            "--text-weight": ("0", "5"),
            "--text-color": ("fff", "gg0000", "123456789", "123456\n"),
            "--text-outline-color": ("bad",),
            "--text-outline-width": ("-1", "1.1"),
            "--text-tracking": ("257",),
            "--text-sine": ("2:3", "nan:2:1", "101:2:1", "2:4097:1", "2:3:inf"),
            "--text-style": (":::::extra", ":0", "::bad", "::::2"),
            "--font": ("",),
        }
        for option, values in invalid.items():
            for value in values:
                with self.subTest(option=option, value=value):
                    result = self.run_demo(option, value)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn(option, result.stderr)
                    self.assertEqual(result.stdout, "")
        for option in (*invalid, "--text", "-t"):
            result = self.run_demo(option)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(f"missing value for {option}", result.stderr)

    def test_stdin_text_records_and_eof(self):
        expected = self.render_dump("-t", "Hello ", "--text-speed", "0")
        for mode in ((), ("--retained",)):
            data = self.render_dump("-t", "-", "--text-speed", "0", *mode, input="Ignored\n\nHello\n")
            self.assertEqual(data, expected)
            self.assertEqual(self.render_dump("-t", "-", "--text-speed", "0", *mode, input="Hello "), expected)

    def test_stdin_rejects_overlong_or_binary_records(self):
        for data in ("x" * 65536, "hello\0world"):
            result = self.run_demo("-t", "-", "--retained", "-n", "40",
                                   "--warmup", "0", input=data)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("stdin text record", result.stderr)

    def test_missing_text_font_reports_runtime_error(self):
        result = self.run_demo("--font", "/nonexistent/hub75-font", "-n", "1")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("cannot load SDF font", result.stderr)

    def test_stdin_partial_record_does_not_block_shutdown(self):
        process = subprocess.Popen([*OFFSCREEN_CMD, "-t", "-", "--retained"],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True)
        try:
            process.stdin.write("partial record")
            process.stdin.flush()
            time.sleep(.3)
            process.send_signal(signal.SIGINT)
            stdout, stderr = process.communicate(timeout=3)
            self.assertEqual(process.returncode, 0, stderr)
            json.loads(stdout)
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()

    def test_gpio_is_default_and_offscreen_is_opt_in(self):
        # A one-slot queue is valid offscreen but is rejected by weighted GPIO
        # config validation before the runtime can touch hardware.
        args = ["--output-mode", "row-major", "--queue-depth", "1",
                "--frames", "1", "--warmup", "0"]
        for mode in ([], ["--gpio"]):
            with self.subTest(mode=mode):
                result = subprocess.run([str(BINARY), *mode, *args], capture_output=True,
                                        text=True, timeout=10)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("physical weighted output requires queue depth >=2", result.stderr)
        result = self.run_demo(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["frames"], 1)

    def test_plane_major_and_row_major_weighted_modes(self):
        option = ("--output-mode", "plane-major")
        args = ("--pwm-bits", "10", "-n", "1", "--warmup", "0", "-v")
        for mode, expected_label in (
            ((), "weighted-bcm (plane-major)"),
            (option, "weighted-bcm (plane-major)"),
            (("--output-mode", "row-major"), "weighted-bcm (row-major)"),
        ):
            with self.subTest(mode=mode):
                result = self.run_demo(*mode, *args)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(expected_label, result.stderr)
                self.assertIn("10 bits", result.stderr)
                self.assertIn("Dither temporal n/a", result.stderr)
        result = self.run_demo(*option, "--temporal-dither")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("requires --output-mode equal-slot", result.stderr)

    def test_frame_limit_and_inferred_topology(self):
        result = self.run_demo("-W", "192", "-H", "192",
                               "--warmup", "0", "-n", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        stats = json.loads(result.stdout)
        self.assertEqual(stats["frames"], 2)
        self.assertEqual((stats["width"], stats["height"]), (192, 192))

    def test_final_panel_size_used_regardless_of_order(self):
        result = self.run_demo("--width", "96", "--panel-width", "32",
                               "--height", "32", "--panel-height", "32",
                               "--warmup", "0", "--frames", "1")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_nondivisible_inference_rejected(self):
        result = self.run_demo("--width", "65", "--frames", "1")
        self.assertEqual(result.returncode, 2)
        self.assertIn("multiples of panel size", result.stderr)

    def test_explicit_topology_not_inferred(self):
        result = self.run_demo("-W", "65", "-c", "1",
                               "--warmup", "0", "-n", "1")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_seconds_limit_and_row_major_mode(self):
        start = time.monotonic()
        result = self.run_demo("--seconds", "1", "--warmup", "0", "--output-mode", "row-major")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertGreaterEqual(time.monotonic() - start, 0.9)

    def test_forever_until_signal(self):
        for args in ([], ["--seconds", "-1"], ["--seconds", "forever"]):
            with self.subTest(args=args):
                process = subprocess.Popen([*OFFSCREEN_CMD, *args], stdout=subprocess.PIPE,
                                           stderr=subprocess.PIPE, text=True)
                try:
                    time.sleep(0.3)
                    self.assertIsNone(process.poll())
                    process.send_signal(signal.SIGINT)
                    stdout, stderr = process.communicate(timeout=10)
                    self.assertEqual(process.returncode, 0, stderr)
                    json.loads(stdout)
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.communicate()

    def test_verbose_redirected_snapshots_and_clean_stdout(self):
        for mode in ([], ["--retained"]):
            with self.subTest(mode=mode):
                result = self.run_demo("--verbose", "--seconds", "1", "--warmup", "0", *mode)
                self.assertEqual(result.returncode, 0, result.stderr)
                json.loads(result.stdout)
                self.assertNotIn("\x1b", result.stderr)
                self.assertGreaterEqual(result.stderr.count("HUB75  /  LIVE RUNTIME"), 2)
                for metric in ("Content FPS", "target 60", "Panel refresh     n/a",
                               "CPU", "2s avg; 100% = 1 core", "RSS", "Input queue", "Latency avg", "Stage ms/frame",
                               "Totals:", "weighted-bcm", "curve CIE", "UI 500 ms", "Brightness 200/254", "playback speed 1x"):
                    self.assertIn(metric, result.stderr)

    def test_brightness_values(self):
        for flag in ("--brightness", "-b"):
            for brightness in (0, 32, 200, 254):
                with self.subTest(flag=flag, brightness=brightness):
                    result = self.run_demo(flag, str(brightness), "--verbose",
                                           "--frames", "1", "--warmup", "0")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    json.loads(result.stdout)
                    self.assertIn(f"Brightness {brightness}/254", result.stderr)

    def test_invalid_brightness_reports_error(self):
        for args in (["--brightness"], ["-b"], ["--brightness", "-1"],
                     ["--brightness", "255"], ["--brightness", "bad"],
                     ["--brightness", "4294967296"]):
            with self.subTest(args=args):
                result = self.run_demo(*args)
                self.assertEqual(result.returncode, 2)
                self.assertIn(args[0], result.stderr)
                self.assertEqual(result.stdout, "")

    def test_dither_options(self):
        for spatial in ("--dither", "-d"):
            with self.subTest(spatial=spatial):
                # Output-mode follows the flags: validation must use the
                # final configuration, not argument order.
                result = self.run_demo("--temporal-dither", spatial, "2",
                                       "--output-mode", "equal-slot",
                                       "--frames", "2", "--warmup", "0", "--verbose")
                self.assertEqual(result.returncode, 0, result.stderr)
                json.loads(result.stdout)
                self.assertIn("Dither temporal on  |  spatial 2", result.stderr)
                self.assertIn("offscreen: not applied", result.stderr)

    def test_spatial_dither_endpoints(self):
        for level in (0, 10):
            result = self.run_demo("--output-mode", "equal-slot", "--dither", str(level),
                                   "--frames", "1", "--warmup", "0", "--verbose")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f"Dither temporal off  |  spatial {level}", result.stderr)

    def test_invalid_spatial_dither(self):
        for option in ("--dither", "-d"):
            for value in ("-1", "11", "0.5", "nan", "inf", "bad"):
                with self.subTest(option=option, value=value):
                    result = self.run_demo("--output-mode", "equal-slot", option, value)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(option, result.stderr)
            result = self.run_demo(option)
            self.assertEqual(result.returncode, 2)
            self.assertIn("missing value", result.stderr)

    def test_weighted_dither_not_silently_ignored(self):
        result = self.run_demo("--temporal-dither", "--output-mode", "row-major", "--frames", "1")
        self.assertEqual(result.returncode, 2)
        self.assertIn("requires --output-mode equal-slot", result.stderr)
        self.assertEqual(result.stdout, "")
        # Weighted BCM supports fixed spatial dithering independently of --temporal-dither.
        for option in ("--dither", "-d"):
            for level in (0, 1, 2, 10):
                result = self.run_demo(option, str(level), "--frames", "1", "--warmup", "0",
                                       "--verbose")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"Dither temporal n/a  |  spatial {level}", result.stderr)
                self.assertIn("offscreen: not applied", result.stderr)

    def test_two_tier_help(self):
        for flag in ("-h", "--help"):
            with self.subTest(flag=flag):
                basic = self.run_demo(flag)
                self.assertEqual(basic.returncode, 0, basic.stderr)
                for item in ("-W, --width", "-H, --height", "-f, --fps", "-b, --brightness",
                             "-i, --file", "-l, --loop", "-s, --speed", "--fxaa",
                             "-t, --text", "--font", "--help-all", "Examples:"):
                    self.assertIn(item, basic.stdout)
                # Esoteric hardware options belong in --help-all, not basic help.
                for advanced in ("--pwm-lsb-ns", "--frame-pause-us", "--pio-oe",
                                 "--camera-mode", "--auto-trim-dark", "--temporal-dither",
                                 "--text-tracking", "--text-sine"):
                    self.assertNotIn(advanced, basic.stdout)

        full = self.run_demo("--help-all")
        self.assertEqual(full.returncode, 0, full.stderr)
        for item in ("--output-mode", "plane-major", "row-major", "equal-slot",
                     "--pwm-bits", "--pwm-lsb-ns", "--camera-mode", "--auto-trim-dark",
                     "--pio-oe", "--frame-pause-us", "--no-rt", "--temporal-dither",
                     "--video-shader", "--preserve-aspect", "--fxaa",
                     "--demo", "-o, --dump-rgba", "-n, --frames", "--warmup",
                     "--text-style", "--text-sine", "--text-tracking", "case-insensitive"):
            self.assertIn(item, full.stdout)
        # Removed legacy flags should not appear.
        for removed in ("--video-record", "--quant-dither", "--shader-aa", "--text-message"):
            self.assertNotIn(removed, full.stdout)

    def test_doctor_preflight_is_readonly_and_succeeds(self):
        result = subprocess.run([str(BINARY), "--doctor"], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        for item in ("HUB75 Runtime Doctor", "Capabilities:", "Platform:",
                     "CPU3 isolation:", "Device /dev/gpiomem0", "Device /dev/pio0",
                     "Real-time scanner:"):
            self.assertIn(item, result.stdout)
        self.assertEqual(result.stderr, "")

    def test_camera_mode_option(self):
        ok = self.run_demo("--offscreen", "--output-mode", "plane-major",
                           "--camera-mode", "--frames", "2")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        bad = self.run_demo("--offscreen", "--output-mode", "equal-slot",
                            "--camera-mode", "--frames", "1")
        self.assertEqual(bad.returncode, 2)
        self.assertIn("--camera-mode requires a weighted output mode", bad.stderr)

    def test_auto_trim_dark_option_and_dashboard(self):
        ok = self.run_demo("--output-mode", "plane-major",
                           "-W", "192", "-H", "192",
                           "--pwm-bits", "11", "-b", "64",
                           "--auto-trim-dark", "-v",
                           "--warmup", "0", "-n", "1")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn("active bits 8/11", ok.stderr)
        untrimmed = self.run_demo("--output-mode", "plane-major",
                                  "-W", "192", "-H", "192",
                                  "--pwm-bits", "11", "-b", "64",
                                  "-v", "--warmup", "0", "-n", "1")
        self.assertEqual(untrimmed.returncode, 0, untrimmed.stderr)
        self.assertIn("active bits 11/11", untrimmed.stderr)
        bad = self.run_demo("--output-mode", "equal-slot",
                            "--auto-trim-dark", "--frames", "1")
        self.assertEqual(bad.returncode, 2)
        self.assertIn("--auto-trim-dark requires a weighted output mode", bad.stderr)

    def test_file_requires_path(self):
        for args in (["--file"], ["-i"], ["--file", "--frames", "1"]):
            with self.subTest(args=args):
                result = self.run_demo(*args)
                self.assertEqual(result.returncode, 2)
                self.assertIn(f"missing value for {args[0]}", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_unknown_file_types(self):
        for path in ("", "clip", "clip.", "clip.txt", "clip.png", "clip.glsl.bak",
                     "directory.glsl/clip", "directory.mp4/", "clip.MP4.unknown"):
            with self.subTest(path=path):
                result = self.run_demo("--file", path, "--frames", "1")
                self.assertEqual(result.returncode, 2)
                self.assertIn("unsupported file type for --file", result.stderr)
                self.assertIn(repr(path), result.stderr)
                self.assertIn(".glsl", result.stderr)
                self.assertIn(".mp4", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_file_dispatch_by_extension_case_insensitively(self):
        # Missing files exercise the selected adapter without needing EGL or
        # media fixtures. CLI errors return 2; adapter errors return 1.
        with tempfile.TemporaryDirectory() as directory:
            for extensions, diagnostic in (
                (("glsl", "frag", "fs"), "opening shader"),
                (("mp4", "m4v", "mkv", "webm", "mov", "avi", "mpg", "mpeg", "ts", "y4m"),
                 "video must be an existing local regular file"),
            ):
                for extension in extensions:
                    for case in (extension, extension.upper(), extension.title()):
                        with self.subTest(extension=case):
                            path = str(Path(directory) / f"missing.{case}")
                            result = self.run_demo("-i", path, "-n", "1",
                                                   "--warmup", "0")
                            self.assertEqual(result.returncode, 1, result.stderr)
                            self.assertIn(diagnostic, result.stderr)
                            self.assertEqual(result.stdout, "")

    def test_removed_legacy_options_rejected(self):
        for args in (
            ("--shader", "unused.glsl"),
            ("--video", "unused.mp4"),
            ("--video-record",),
            ("--quant-dither",),
            ("-q",),
            ("--shader-aa", "fxaa"),
            ("--text-message", "Hi"),
            ("-e", "Hi"),
            ("--scene",),
            ("--upload",),
            ("--dump", "out.rgba"),
            ("--output-mode", "bcm"),
            ("--output-mode", "weighted-bcm"),
        ):
            with self.subTest(args=args):
                result = self.run_demo(*args)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")

    def test_demo_conflicts(self):
        for flags, expected in (
            (("--demo", "upload", "--file", "unused.glsl"), "--demo cannot be combined with --file"),
            (("--file", "unused.mp4", "--demo", "scene"), "--demo cannot be combined with --file"),
            (("--demo", "upload", "--retained"), "--demo upload cannot be combined with --retained"),
            (("--shadows",), "--shadows requires --demo scene"),
        ):
            with self.subTest(flags=flags):
                result = self.run_demo(*flags, "--frames", "1")
                self.assertEqual(result.returncode, 2)
                self.assertIn(expected, result.stderr)
                self.assertEqual(result.stdout, "")

    def test_file_video_playback_with_loop_and_controls(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.Mp4"
            # FFmpeg probes the stream independently of its extension. A tiny
            # Y4M stream avoids an external encoder/ffmpeg CLI dependency while
            # exercising mixed-case extension dispatch into the video adapter.
            # Two frames: consuming five proves --loop survives auto-selection.
            frame = b"FRAME\n" + bytes([81]) * 256 + bytes([90]) * 64 + bytes([240]) * 64
            video.write_bytes(b"YUV4MPEG2 W16 H16 F10:1 Ip A1:1 C420jpeg\n" + frame * 2)
            result = self.run_demo("-i", str(video), "-l", "-s", "2",
                                   "-b", "32", "--output-mode", "equal-slot",
                                   "--temporal-dither", "-d", "2", "-v",
                                   "-f", "10", "-n", "5", "--warmup", "0")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertGreaterEqual(json.loads(result.stdout)["frames"], 5)
            for metric in (f"Source: {video}", "playback speed 2x", "Brightness 32/254",
                           "Dither temporal on  |  spatial 2", "offscreen: not applied"):
                self.assertIn(metric, result.stderr)

    def test_invalid_speed_reports_error(self):
        values = ("0", "-1", "0.0001", "100.1", "nan", "-nan", "inf", "-inf",
                  "1e100", "1e-100", "bad", "1x", "")
        for value in values:
            with self.subTest(value=value):
                result = self.run_demo("--speed", value, "--file", "unused.glsl")
                self.assertEqual(result.returncode, 2)
                self.assertIn("--speed", result.stderr)
                self.assertEqual(result.stdout, "")
        result = self.run_demo("--speed")
        self.assertEqual(result.returncode, 2)
        self.assertIn("missing value for --speed", result.stderr)

    def test_speed_requires_media(self):
        result = self.run_demo("--speed", "0.5", "--frames", "1")
        self.assertEqual(result.returncode, 2)
        self.assertIn("--speed requires --file", result.stderr)

    def test_valid_speed_parses_before_missing_media_error(self):
        # A nonexistent shader fails in the runtime, not the CLI. This checks
        # accepted endpoints without requiring an EGL-capable test host.
        with tempfile.TemporaryDirectory() as directory:
            missing = str(Path(directory) / "missing.glsl")
            for value in ("0.001", "0.5", "1", "2", "100"):
                with self.subTest(value=value):
                    result = self.run_demo("--speed", value, "--file", missing,
                                           "--frames", "1", "--warmup", "0")
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn("runtime:", result.stderr)
                    self.assertNotIn("--speed", result.stderr)

    @unittest.skipUnless(os.environ.get("H75_TEST_GPU") == "1", "set H75_TEST_GPU=1 for EGL tests")
    def test_speed_scales_shader_time_and_delta(self):
        with tempfile.TemporaryDirectory() as directory:
            shader = Path(directory) / "speed.GlSl"
            dump = Path(directory) / "rgba.bin"
            shader.write_text("void mainImage(out vec4 c, in vec2 p) {\n"
                              "    c = vec4(iTime, iTimeDelta, 0.0, 1.0);\n}\n")
            pixels = []
            for speed in ("0.5", "2"):
                result = self.run_demo("-i", str(shader), "-s", speed,
                                       "-f", "10", "-n", "4", "--warmup", "0",
                                       "-o", str(dump), "-v")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"playback speed {speed}x", result.stderr)
                pixels.append(dump.read_bytes()[:4])
            # At 10 FPS, delta ~= 0.1 s. Startup may consume one frame before
            # the CLI captures its frame-count baseline; don't assume the dump
            # is always exactly the fourth generated frame (time 0.3 vs 0.4 s).
            self.assertGreaterEqual(pixels[0][0], 25)
            self.assertLessEqual(pixels[0][0], 70)
            self.assertAlmostEqual(pixels[0][1], 13, delta=10)
            for slow, fast in zip(pixels[0][:2], pixels[1][:2]):
                self.assertGreater(fast, slow * 2.5)
                self.assertLess(fast, slow * 6)

    def test_unknown_option_reports_error(self):
        for args in (("--not-an-option", "32"), ("--not-an-option",)):
            with self.subTest(args=args):
                result = self.run_demo(*args)
                self.assertEqual(result.returncode, 2)
                self.assertIn("unknown option '--not-an-option'", result.stderr)
                self.assertIn("--help", result.stderr)

    def test_nonverbose_stays_quiet(self):
        result = self.run_demo("--frames", "1", "--warmup", "0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")

    def test_verbose_terminal_restored_on_interrupt(self):
        self.check_terminal(100, 18)

    def test_narrow_terminal_clipping(self):
        self.check_terminal(40, 8)

    def test_no_color_preserves_terminal_dashboard(self):
        self.check_terminal(100, 18, no_color=True)

    def test_fixed_colors_with_truecolor_environment(self):
        self.check_terminal(100, 18, truecolor=True)

    def check_terminal(self, width, height, no_color=False, truecolor=False):
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", height, width, 0, 0))
        process = subprocess.Popen([*OFFSCREEN_CMD, "-v", "--retained"],
                                   stdout=subprocess.PIPE, stderr=slave, text=True,
                                   env={**os.environ, "TERM": "xterm-256color",
                                        "NO_COLOR": "1" if no_color else "",
                                        "COLORTERM": "truecolor" if truecolor else ""})
        os.close(slave)
        chunks = []

        def read_terminal():
            while True:
                try:
                    chunk = os.read(master, 65536)
                except OSError:
                    break  # Linux PTYs return EIO after the slave closes.
                if not chunk:
                    break
                chunks.append(chunk)

        # Styled frames can exceed the PTY buffer; drain while the child runs.
        reader = threading.Thread(target=read_terminal, daemon=True)
        reader.start()
        try:
            time.sleep(0.7)
            process.send_signal(signal.SIGINT)
            stdout, _ = process.communicate(timeout=10)
            self.assertEqual(process.returncode, 0)
            json.loads(stdout)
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
                # Label and value have separate SGR spans, not a whole-row tint.
                self.assertIn("\x1b[0;94mRUNNING", screen)
                self.assertIn("Content FPS \x1b[0;94m", screen)
                self.assertIn("\x1b[0m", screen)
                self.assertNotIn("38;5;", screen)
                self.assertNotIn("38;2;", screen)
            self.assertNotIn("Values:", screen)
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

    def test_invalid_seconds(self):
        for value in ("0", "-2", "nope"):
            self.assertEqual(self.run_demo("--seconds", value).returncode, 2)

    def test_shader_bloom_validation(self):
        for bad in (("--bloom", "0.5"),
                    ("--file", "unused.mp4", "--bloom", "0.5"),
                    ("--file", "unused.glsl", "--bloom", "-0.1"),
                    ("--file", "unused.glsl", "--bloom", "4.1"),
                    ("--file", "unused.glsl", "--bloom", "nan"),
                    ("--file", "unused.glsl", "--bloom-threshold", "0.5"),
                    ("--file", "unused.glsl", "--bloom", "0", "--bloom-threshold", "0.5"),
                    ("--file", "unused.glsl", "--bloom", "0.5", "--bloom-threshold", "1.5")):
            with self.subTest(bad=bad):
                self.assertEqual(self.run_demo(*bad).returncode, 2)

    @unittest.skipUnless(os.environ.get("H75_TEST_GPU") == "1", "set H75_TEST_GPU=1 for EGL tests")
    def test_shader_bloom_rendering(self):
        with tempfile.TemporaryDirectory() as td:
            shader = Path(td) / "spot.glsl"
            shader.write_text(
                "void mainImage(out vec4 c, in vec2 p) {\n"
                "    vec2 d = abs(p - iResolution.xy * 0.5);\n"
                "    float on = step(max(d.x, d.y), 2.0);\n"
                "    c = vec4(vec3(on), 1.0);\n"
                "}\n"
            )
            plain = self.render_dump("--file", str(shader))
            low = self.render_dump("--file", str(shader), "--bloom", "0.5")
            high = self.render_dump("--file", str(shader), "--bloom", "1.5",
                                    "--bloom-threshold", "0.5")
            combo = self.render_dump("--file", str(shader), "--fxaa", "--bloom", "1.0")
            # 128x64 canvas: center is (64, 32); 3 px outside the 4x4 spot is (68, 32).
            halo = (32 * 128 + 68) * 4
            self.assertEqual(plain[halo:halo + 3], bytes((0, 0, 0)))
            self.assertGreater(low[halo], 0)
            self.assertGreater(high[halo], low[halo])
            self.assertGreater(combo[halo], 0)
            self.assertEqual(high[:3], bytes((0, 0, 0)))

    @unittest.skipUnless(os.environ.get("H75_TEST_GPU") == "1", "set H75_TEST_GPU=1 for EGL tests")
    def test_shader_compile_loading_screen(self):
        # Self-contained shader whose unrolled transcendental chain takes >0.3 s to
        # compile with Mesa's disk cache disabled, reliably exercising both stages.
        lines = [
            "void mainImage(out vec4 c, in vec2 p) {",
            "    vec4 v = vec4(p / iResolution.xy, iTime, 1.0);",
        ]
        for i in range(60):
            lines.append(
                f"    v = sin(v * 1.13 + float({i})) * cos(v.yzwx * 1.27) + fract(v.zwxy * 0.73);"
            )
        lines.extend(["    c = vec4(abs(v.rgb), 1.0);", "}"])

        with tempfile.TemporaryDirectory() as td:
            shader = Path(td) / "heavy.glsl"
            shader.write_text("\n".join(lines) + "\n")
            wide_shader = Path(td) / ("水" * 20 + ".glsl")
            wide_shader.write_text("\n".join(lines) + "\n")

            def run_pty(extra_args, width=80, height=20, no_color=False,
                        target=shader, extra_env=None):
                master, slave = pty.openpty()
                fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", height, width, 0, 0))
                env = {**os.environ, "TERM": "xterm-256color",
                       "MESA_SHADER_CACHE_DISABLE": "true",
                       "NO_COLOR": "1" if no_color else "",
                       **(extra_env or {})}
                process = subprocess.Popen(
                    [*OFFSCREEN_CMD, "-W", "64", "-H", "64", "-i", str(target),
                     "-n", "2", "--warmup", "0", *extra_args],
                    stdout=subprocess.PIPE, stderr=slave, text=True, env=env)
                os.close(slave)
                chunks = []

                def read_terminal():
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
                    stdout, _ = process.communicate(timeout=30)
                    reader.join(timeout=2)
                    self.assertFalse(reader.is_alive())
                    screen = b"".join(chunks).decode("utf-8", errors="strict")
                    return process.returncode, stdout, screen
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.communicate()
                    reader.join(timeout=2)
                    os.close(master)

            def display_width(text):
                import unicodedata
                total = 0
                for ch in text:
                    if unicodedata.combining(ch):
                        continue
                    total += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
                return total

            # 1. Verbose PTY: full-screen UTF-8 animated compiling screen, no 0.0 FPS dead screen.
            rc, out, screen = run_pty(["-v"], width=80, height=20, no_color=False)
            self.assertEqual(rc, 0)
            self.assertGreaterEqual(json.loads(out)["frames"], 2)
            self.assertIn("COMPILING", screen)
            self.assertIn("Compiling shader...", screen)
            self.assertTrue(any(ch in screen for ch in "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"))
            self.assertIn("░", screen)
            self.assertIn("█", screen)
            self.assertTrue(screen.endswith("\x1b[?25h\x1b[?1049l"))
            self.assertNotIn("Content FPS     0.0", screen)

            # 2. Narrow PTY + NO_COLOR + CJK filename: respects display-cell width/height, valid UTF-8, no SGR colors.
            rc, out, screen = run_pty(["-v"], width=40, height=8, no_color=True, target=wide_shader)
            self.assertEqual(rc, 0)
            self.assertNotRegex(screen, r"\x1b\[[0-9;]*m")
            self.assertIn("Compiling shader...", screen)
            for snapshot in screen.split("\x1b[H")[1:]:
                plain = re.sub(r"\x1b\[[?0-9;]*[A-Za-z]", "", snapshot)
                self.assertTrue(all(display_width(row) < 40 for row in plain.splitlines()))
                self.assertLessEqual(len(plain.splitlines()), 7)

            # 3. Non-verbose PTY: inline animated spinner shown deterministically and cleared cleanly.
            rc, out, screen = run_pty([], width=80, height=20, no_color=False,
                                      extra_env={"H75_COMPILE_INLINE_DELAY_MS": "0"})
            self.assertEqual(rc, 0)
            self.assertGreaterEqual(json.loads(out)["frames"], 2)
            self.assertIn("Compiling shader...", screen)
            self.assertTrue(any(ch in screen for ch in "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"))
            self.assertTrue(screen.endswith("\r\x1b[2K\x1b[?25h"))

            # 4. Redirected stderr verbose: single plain-text notice, no 0.0 FPS spam, clean JSON stdout.
            env = {**os.environ, "MESA_SHADER_CACHE_DISABLE": "true"}
            res = subprocess.run(
                [*OFFSCREEN_CMD, "-W", "64", "-H", "64", "-i", str(shader),
                 "-n", "2", "--warmup", "0", "-v"],
                capture_output=True, text=True, timeout=30, env=env)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertGreaterEqual(json.loads(res.stdout)["frames"], 2)
            self.assertTrue(res.stderr.startswith(f"Compiling shader: {shader}..."))
            self.assertNotIn("Content FPS     0.0", res.stderr)


if __name__ == "__main__":
    unittest.main()
