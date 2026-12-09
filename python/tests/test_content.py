"""Native text/video tests; EGL tests require explicit HUB75_TEST_GPU=1.

Fixtures are generated in temporary directories: no bundled font/media licenses
or external NumPy/Pillow/ffmpeg command-line dependencies are needed.
"""
import os
from pathlib import Path
import struct
import tempfile
import time
import unittest
import zlib

import hub75gpu as h


def png_gray(path, width=8, height=8):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    pixels = b"".join(b"\0" + bytes(255 if 1 <= x < width - 1 and 1 <= y < height - 1 else 0
                                   for x in range(width)) for y in range(height))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))


def font_fixture(path):
    png_gray(path / "A.png")
    (path / "metrics.csv").write_text("char,advance_width,bearing_x,bearing_y,width,height,path\nA,8,0,0,8,8,A.png\n")


def display():
    return h.Display(h.DisplayConfig(width=32, height=16, offscreen=True, fps=120))


@unittest.skipUnless(h.capabilities().get("text"), "build has no PNG/SDF font loader")
class TextTests(unittest.TestCase):
    def test_retained_font_and_cached_text_colors(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            font_fixture(path)
            font = h.Font(path)
            text = h.Text(font, "AA", color=(220, 30, 75), position=(2, 1))
            font.close()
            self.assertEqual(text.position, (2, 1))
            self.assertEqual(text.speed, 0)
            self.assertGreater(text.dimensions[0], 8)
            batch = h.DrawList().clear().text(text)
            with display() as d:
                with d.frame() as frame:
                    frame.draw(batch)
                pixels = d.snapshot()
                lit = [tuple(pixels[i:i+4]) for i in range(0, len(pixels), 4) if pixels[i]]
                self.assertTrue(lit)
                self.assertTrue(all(r > b > g for r, g, b, a in lit))
                # Rendering must not overwrite the allocation dimensions used
                # for subsequent cached blits and scrolling wrap timing.
                with d.frame() as frame:
                    frame.draw(batch)
                self.assertEqual(pixels, d.snapshot())
                text.set_text("A")
                text.color = (10, 240, 40, 255)
                with d.frame() as frame:
                    frame.draw(batch)
                self.assertNotEqual(pixels, d.snapshot())

    def test_native_scroll_sine_and_live_updates(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            font_fixture(path)
            text = h.Text(h.Font(path), "AAAA", speed=24)
            text.sine = (2, 2, 1)
            batch = h.DrawList().clear().text(text)
            with display() as d:
                playback = d.play(batch)
                playback.ready(2)
                time.sleep(.04)
                before = d.snapshot()
                text.set_text("AA")
                text.weight = 1.1
                time.sleep(.08)
                playback.stop(2)
                self.assertNotEqual(before, d.snapshot())
                self.assertGreater(d.stats()["submitted"], 2)

    def test_extreme_metrics_layout_fails_without_integer_overflow(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            font_fixture(path)
            metrics = path / "metrics.csv"
            metrics.write_text(metrics.read_text().replace("A,8,", "A,4096,"))
            font = h.Font(path, size=256)
            text = h.Text(font, "A" * 65535)
            d = display().start()
            p = d.play(h.DrawList().text(text))
            with self.assertRaises(MemoryError):
                p.wait(2)
            self.assertIsInstance(p.error, MemoryError)
            self.assertIsInstance(d.error, MemoryError)
            with self.assertRaises(MemoryError):
                d.close()
            self.assertTrue(d.closed)
            self.assertIsInstance(d.error, MemoryError)

    def test_invalid_font_and_text(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            with self.assertRaises(OSError):
                h.Font(path / "missing")
            font_fixture(path)
            metrics = path / "metrics.csv"
            original = metrics.read_text()
            metrics.write_text(original.replace("A,8,", "A,nan,"))
            with self.assertRaises(OSError):
                h.Font(path, size=16)
            metrics.write_text(original)
            font = h.Font(path)
            for text in ("\0", "snowman \u2603"):
                with self.assertRaises(ValueError):
                    h.Text(font, text)

    def test_phase2_font_scale_and_text_effects_parity(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            font_fixture(path)
            font = h.Font(path)
            self.assertAlmostEqual(font.line_height, 8.0, places=4)
            scaled = font.scaled(16.0)
            self.assertAlmostEqual(scaled.line_height, 16.0, places=3)
            with self.assertRaises(ValueError):
                font.scaled(0)

            txt = h.Text(font, "AA", position=(2, 2))
            self.assertEqual(txt.text, "AA")
            txt.text = "AAA"
            self.assertEqual(txt.text, "AAA")
            txt.set_text("AA")
            self.assertEqual(txt.text, "AA")

            # Line extents & effect properties
            top, bottom, height = txt.line_extents
            self.assertAlmostEqual(top + bottom, height, places=4)
            self.assertGreater(height, 0.0)
            txt.glow_radius = 0.5
            txt.glow_color = (255, 128, 0, 200)
            txt.outline_smooth = 0.2
            txt.softness = 0.15
            txt.valign = h.TextVAlign.TOP
            txt.orientation = h.TextOrientation.VERTICAL
            self.assertAlmostEqual(txt.glow_radius, 0.5, places=5)
            self.assertEqual(txt.glow_color, (255, 128, 0, 200))
            self.assertAlmostEqual(txt.outline_smooth, 0.2, places=5)
            self.assertAlmostEqual(txt.softness, 0.15, places=5)
            self.assertEqual(txt.valign, h.TextVAlign.TOP)
            self.assertEqual(txt.orientation, h.TextOrientation.VERTICAL)

            # RGB 3-tuple accepted for glow_color / outline_color / color
            txt.glow_color = (10, 20, 30)
            self.assertEqual(txt.glow_color, (10, 20, 30, 255))

            # Validation errors
            for attr, bad in (
                ("glow_radius", -0.1),
                ("glow_radius", 1.5),
                ("outline_smooth", 0.0),
                ("outline_smooth", 1.5),
                ("softness", 0.0),
                ("softness", 1.5),
                ("valign", 3),
                ("orientation", 2),
            ):
                with self.assertRaises(ValueError):
                    setattr(txt, attr, bad)

            # Render vertical + glowing + wrap=True with speed=0
            txt.wrap = True
            txt.speed = 0
            with display() as d:
                with d.frame() as f:
                    f.clear().text(txt)
                vpx = d.snapshot()
                self.assertTrue(any(vpx[i] or vpx[i + 1] or vpx[i + 2]
                                    for i in range(0, len(vpx), 4)))
                txt.orientation = h.TextOrientation.HORIZONTAL
                txt.valign = h.TextVAlign.BOTTOM
                with d.frame() as f:
                    f.clear().text(txt)
                hpx = d.snapshot()
                self.assertNotEqual(vpx, hpx)
            txt.close()
            scaled.close()
            font.close()


@unittest.skipUnless(h.capabilities()["video"], "CPU-only installation")
class VideoTests(unittest.TestCase):
    def fixture(self, path):
        # image2/PPM is a real FFmpeg video stream with one frame and EOF. This
        # checks drain/EOF without an external video encoder or ffmpeg binary.
        path.write_bytes(b"P6\n8 8\n255\n" + bytes((120, 40, 200)) * 64)

    def test_local_decode_rgba_eof_and_mode_transition(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "frame.ppm"
            self.fixture(path)
            with display() as d:
                p = d.play_video(path)
                p.ready(2)
                p.wait(3)
                self.assertFalse(p.playing)
                pixels = d.snapshot()
                self.assertEqual(pixels[:4], bytes((120, 40, 200, 255)))
                self.assertEqual(d.stats()["submitted"], 1)
                with d.frame() as f:
                    f.clear((1, 2, 3))
                self.assertEqual(d.snapshot()[:4], bytes((1, 2, 3, 255)))

    def test_preserve_aspect_centers_opaque_black_bars(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "frame.ppm"
            self.fixture(path)
            for preserve in (False, True):
                config = h.DisplayConfig(width=32, height=16, offscreen=True,
                                         video_preserve_aspect=preserve)
                with h.Display(config) as d:
                    p = d.play_video(path)
                    p.ready(2)
                    p.wait(3)
                    pixels = d.snapshot()
                    for y in range(16):
                        for x in range(32):
                            expected = (0, 0, 0, 255) if preserve and (x < 8 or x >= 24) else (120, 40, 200, 255)
                            offset = (y * 32 + x) * 4
                            self.assertEqual(pixels[offset:offset + 4], bytes(expected))

    def test_loop_and_stop(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "frame.ppm"
            self.fixture(path)
            with display() as d:
                p = d.play_video(path, loop=True)
                p.ready(2)
                time.sleep(.16)
                p.stop(2)
                self.assertGreaterEqual(d.stats()["submitted"], 2)

    def test_invalid_file_and_network_are_exceptions(self):
        for path in ("/nonexistent/hub75.mp4", "https://example.invalid/video.mp4"):
            d = display().start()
            try:
                p = d.play_video(path)
                with self.assertRaises(OSError):
                    p.wait(3)
            finally:
                try:
                    d.close(3)
                except OSError:
                    pass
            self.assertTrue(d.closed)


@unittest.skipUnless(h.capabilities()["shader"] and os.environ.get("HUB75_TEST_GPU") == "1",
                     "EGL tests require GPU build and explicit HUB75_TEST_GPU=1 (no GPIO)")
class ShaderTests(unittest.TestCase):
    def test_motion_diagnostic_dynamic_rows_are_coherent(self):
        # Exercise the real shader/readback -> RGBA queue -> snapshot path at
        # the reported topology size, but NEVER initialize GPIO. Accelerated
        # shader time covers both directions and holds without a 20-second test.
        shader = Path(__file__).resolve().parents[2] / "shaders" / "motion_coherence.glsl"
        config = h.DisplayConfig(width=192, height=192, offscreen=True, fps=100)
        positions = set()
        with h.Display(config) as d:
            p = d.play_shader(shader, time_scale=10)
            p.ready(10)
            deadline = time.monotonic() + 3
            while d.stats()["consumed"] == 0:
                self.assertLess(time.monotonic(), deadline, "no shader frame delivered")
                time.sleep(.01)
            end = time.monotonic() + 2
            while time.monotonic() < end:
                pixels = d.snapshot()
                row = pixels[:192 * 4]
                self.assertEqual(pixels, row * 192)
                bright = tuple(x for x in range(192) if row[x * 4] == 255)
                self.assertEqual(len(bright), 6)
                for x in range(192):
                    value = 255 if x in bright else 0
                    self.assertEqual(row[x * 4:x * 4 + 4], bytes((value, value, value, 255)))
                positions.add(bright)
                time.sleep(.02)
            p.stop(3)
        self.assertGreater(len(positions), 2, "must check multiple moving frames, not one snapshot")

    def test_shader_and_cpu_overlay(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "solid.glsl"
            path.write_text("void mainImage(out vec4 c,in vec2 p){c=vec4(1.,0.,0.,1.);}")
            overlay = h.DrawList().pixel(0, 0, (0, 255, 0))
            with display() as d:
                p = d.play_shader(path, overlay=overlay)
                p.ready(10)
                time.sleep(.05)
                p.stop(3)
                pixels = d.snapshot()
                self.assertEqual(pixels[:8], bytes((0, 255, 0, 255, 255, 0, 0, 255)))

    def test_shader_fxaa_smooths_diagonal_at_native_resolution(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "diagonal.glsl"
            path.write_text("void mainImage(out vec4 c, in vec2 p) {\n"
                            "    vec2 pixel = p / iResolution.xy * vec2(128, 64);\n"
                            "    float edge = step(8.0 + 0.37 * pixel.x, pixel.y);\n"
                            "    c = vec4(vec3(edge), pixel.y < 32.0 ? 0.25 : 0.75);\n"
                            "}\n")
            config = h.DisplayConfig(width=128, height=64, offscreen=True, fps=120)

            def render_once(fxaa=None):
                with h.Display(config) as d:
                    p = d.play_shader(path) if fxaa is None else d.play_shader(path, fxaa=fxaa)
                    p.ready(10)
                    deadline = time.monotonic() + 3
                    while d.stats()["consumed"] == 0:
                        self.assertLess(time.monotonic(), deadline)
                        time.sleep(.01)
                    p.stop(3)
                    return d.snapshot()

            default_img = render_once(None)
            off = render_once(False)
            aa = render_once(True)
            self.assertEqual(off, default_img)
            self.assertEqual(set(off[0::4]), {0, 255})
            self.assertTrue(any(0 < red < 255 for red in aa[0::4]))
            row = 128 * 4
            self.assertEqual(aa[:row], bytes([255, 255, 255, 191]) * 128)
            self.assertEqual(aa[-row:], bytes([0, 0, 0, 64]) * 128)
            self.assertEqual(aa[3::4], off[3::4])

    def test_shader_bloom_glows_scales_with_strength_threshold_and_fxaa(self):
        with tempfile.TemporaryDirectory() as td:
            # Bright 4x4 white square centered in a 64x64 black frame.
            bright = Path(td) / "spot.glsl"
            bright.write_text(
                "void mainImage(out vec4 c, in vec2 p) {\n"
                "    vec2 d = abs(p - iResolution.xy * 0.5);\n"
                "    float on = step(max(d.x, d.y), 2.0);\n"
                "    c = vec4(vec3(on), 0.75);\n"
                "}\n"
            )
            # Mid-bright 4x4 square (0.45) to verify bright-pass threshold gating.
            mid = Path(td) / "mid_spot.glsl"
            mid.write_text(
                "void mainImage(out vec4 c, in vec2 p) {\n"
                "    vec2 d = abs(p - iResolution.xy * 0.5);\n"
                "    float on = step(max(d.x, d.y), 2.0);\n"
                "    c = vec4(vec3(on * 0.45), 1.0);\n"
                "}\n"
            )
            config = h.DisplayConfig(width=64, height=64, offscreen=True, fps=120)

            def render_once(shader_path, **kwargs):
                with h.Display(config) as d:
                    p = d.play_shader(shader_path, **kwargs)
                    p.ready(10)
                    deadline = time.monotonic() + 3
                    while d.stats()["consumed"] == 0:
                        self.assertLess(time.monotonic(), deadline)
                        time.sleep(.01)
                    p.stop(3)
                    return d.snapshot()

            off = render_once(bright)
            zero = render_once(bright, bloom=0.0)
            low = render_once(bright, bloom=0.5)
            high = render_once(bright, bloom=1.5)
            combo = render_once(bright, fxaa=True, bloom=1.0)
            self.assertEqual(off, zero)

            # Halo pixel 3 px outside the 4x4 square: black without bloom,
            # glows with bloom, and scales monotonically with bloom strength.
            halo_off = (32 * 64 + 36) * 4
            self.assertEqual(off[halo_off:halo_off + 3], bytes((0, 0, 0)))
            self.assertGreater(low[halo_off], 0)
            self.assertGreater(high[halo_off], low[halo_off])
            self.assertGreater(combo[halo_off], 0)
            # Far corner remains clean black and alpha channel is preserved.
            self.assertEqual(high[:3], bytes((0, 0, 0)))
            self.assertEqual(low[3::4], off[3::4])
            self.assertEqual(combo[3::4], off[3::4])

            # Threshold controls whether mid-bright (0.45) features bloom.
            mid_high_thresh = render_once(mid, bloom=1.5, bloom_threshold=0.8)
            mid_low_thresh = render_once(mid, bloom=1.5, bloom_threshold=0.2)
            self.assertEqual(mid_high_thresh[halo_off], 0)
            self.assertGreater(mid_low_thresh[halo_off], 0)

            # Invalid bloom / threshold values are rejected before starting playback.
            with h.Display(config) as d:
                for bad in ({"bloom": -0.1}, {"bloom": 4.5}, {"bloom": float("nan")},
                            {"bloom": float("inf")}, {"bloom": 1.0, "bloom_threshold": -0.1},
                            {"bloom": 1.0, "bloom_threshold": 1.1},
                            {"bloom": 1.0, "bloom_threshold": float("nan")}):
                    with self.subTest(bad=bad):
                        with self.assertRaises(ValueError):
                            d.play_shader(bright, **bad)

    def test_missing_and_fourth_channel_are_safe(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "channels.glsl"
            path.write_text("void mainImage(out vec4 c,in vec2 p){c=texture(iChannel3,vec2(.5));}")
            with display() as d:
                p = d.play_shader(path)
                p.ready(10)
                time.sleep(.03)
                p.stop(2)
                self.assertEqual(d.snapshot()[:4], bytes((0, 0, 0, 255)))
                png_gray(path.with_suffix(".channel3"))
                p = d.play_shader(path)
                p.ready(10)
                time.sleep(.03)
                p.stop(2)
                self.assertEqual(d.snapshot()[:4], bytes((255, 255, 255, 255)))

    def test_egl_exclusivity_is_recoverable(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "solid.glsl"
            path.write_text("void mainImage(out vec4 c,in vec2 p){c=vec4(1.);}")
            with display() as first:
                p = first.play_shader(path)
                p.ready(10)
                second = display().start()
                try:
                    q = second.play_shader(path)
                    with self.assertRaises(h.BusyError):
                        q.wait(10)
                finally:
                    try:
                        second.close(3)
                    except h.BusyError:
                        pass
                self.assertTrue(p.playing)
                p.stop(3)

    def test_bad_shader_never_exits_process(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bad.glsl"
            path.write_text("this is not GLSL")
            d = display().start()
            try:
                p = d.play_shader(path)
                with self.assertRaises((ValueError, OSError)):
                    p.wait(10)
            finally:
                try:
                    d.close(3)
                except (ValueError, OSError):
                    pass
            self.assertTrue(d.closed)

    def test_video_shader_orientation_transform_fxaa_and_overlay(self):
        with tempfile.TemporaryDirectory() as td:
            # Top half red (240, 20, 20), bottom half blue (20, 20, 240)
            video = Path(td) / "split.ppm"
            top_half = bytes((240, 20, 20)) * (8 * 4)
            bot_half = bytes((20, 20, 240)) * (8 * 4)
            video.write_bytes(b"P6\n8 8\n255\n" + top_half + bot_half)

            passthrough = Path(td) / "pass.glsl"
            passthrough.write_text(
                "void mainImage(out vec4 c, in vec2 p) {\n"
                "    c = texture(iChannel0, p / iResolution.xy);\n"
                "}\n"
            )
            invert_rg = Path(td) / "swap.glsl"
            invert_rg.write_text(
                "void mainImage(out vec4 c, in vec2 p) {\n"
                "    vec4 v = texture(iChannel0, p / iResolution.xy);\n"
                "    c = vec4(v.g, v.r, v.b, 1.0);\n"
                "}\n"
            )
            overlay = h.DrawList().pixel(0, 0, (255, 255, 0))
            with display() as d:
                p = d.play_video(video, shader=passthrough, fxaa=True, overlay=overlay)
                p.ready(10)
                p.wait(5)
                px = d.snapshot()
                # Overlay pixel (0,0) applied after shader
                self.assertEqual(px[:4], bytes((255, 255, 0, 255)))
                # Top-row pixel (2, 1) stays red; bottom-row pixel (2, 14) stays blue
                top_off = (1 * 32 + 2) * 4
                bot_off = (14 * 32 + 2) * 4
                self.assertGreater(px[top_off], 200)
                self.assertLess(px[top_off + 2], 40)
                self.assertGreater(px[bot_off + 2], 200)
                self.assertLess(px[bot_off], 40)

                # Channel-swap shader turns top half green instead of red
                p2 = d.play_video(video, shader=invert_rg)
                p2.ready(10)
                p2.wait(5)
                px2 = d.snapshot()
                self.assertGreater(px2[top_off + 1], 200)
                self.assertLess(px2[top_off], 40)

    def test_retro_tv_shader_on_192x192_video_loop_and_display_fps(self):
        retro = Path(__file__).resolve().parents[2] / "shaders" / "retro_tv.glsl"
        with tempfile.TemporaryDirectory() as td:
            # 10 fps 3-frame Y4M clip -> display at 60 fps produces multiple shader
            # frames per video frame and loops cleanly without recompiling EGL.
            clip = Path(td) / "clip.y4m"
            frames = []
            for y_val, u_val, v_val in ((180, 90, 220), (160, 200, 90), (200, 110, 110)):
                frames.append(
                    b"FRAME\n" + bytes([y_val]) * (16 * 16)
                    + bytes([u_val]) * (8 * 8) + bytes([v_val]) * (8 * 8)
                )
            clip.write_bytes(b"YUV4MPEG2 W16 H16 F10:1 Ip A1:1 C420jpeg\n" + b"".join(frames))
            cfg = h.DisplayConfig(width=192, height=192, offscreen=True, fps=60)
            with h.Display(cfg) as d:
                p = d.play_video(clip, loop=True, shader=retro, time_scale=2.0)
                p.ready(10)
                deadline = time.monotonic() + 5
                while d.stats()["consumed"] < 12:
                    self.assertLess(time.monotonic(), deadline, "video+shader did not render frames")
                    time.sleep(0.01)
                snap = d.snapshot()
                p.stop(5)
            self.assertEqual(len(snap), 192 * 192 * 4)
            # Corner is dark bezel outside rounded CRT aperture; center is bright video.
            self.assertLess(max(snap[:3]), 40)
            center = (96 * 192 + 96) * 4
            self.assertGreater(max(snap[center:center + 3]), 60)

    def test_video_shader_error_recovers_egl_claim(self):
        with tempfile.TemporaryDirectory() as td:
            video = Path(td) / "frame.ppm"
            video.write_bytes(b"P6\n8 8\n255\n" + bytes((120, 40, 200)) * 64)
            bad = Path(td) / "bad.glsl"
            bad.write_text("not valid glsl")
            good = Path(td) / "good.glsl"
            good.write_text("void mainImage(out vec4 c, in vec2 p) { c = texture(iChannel0, p / iResolution.xy); }\n")
            d = display().start()
            try:
                p = d.play_video(video, shader=bad)
                with self.assertRaises((ValueError, OSError)):
                    p.wait(10)
            finally:
                try:
                    d.close(3)
                except (ValueError, OSError):
                    pass
            # Subsequent valid video+shader playback must succeed (no leaked EGL claim).
            with display() as d2:
                p2 = d2.play_video(video, shader=good)
                p2.ready(10)
                p2.wait(5)
                self.assertEqual(d2.snapshot()[:4], bytes((120, 40, 200, 255)))
