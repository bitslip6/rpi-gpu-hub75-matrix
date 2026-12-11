"""Offscreen tests for starter example scripts in python/examples/ (zero GPIO)."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import hub75gpu as h

PACKAGE_DIR = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = PACKAGE_DIR / "examples"


def _run_script(script: Path, *args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if list((PACKAGE_DIR / "hub75gpu").glob("_native*.so")):
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{PACKAGE_DIR}{os.pathsep}{existing}" if existing else str(PACKAGE_DIR)
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=str(cwd) if cwd else None,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _write_y4m_clip(path: Path) -> None:
    frames = []
    for y_val, u_val, v_val in ((180, 90, 220), (160, 200, 90), (200, 110, 110)):
        frames.append(
            b"FRAME\n" + bytes([y_val]) * (16 * 16)
            + bytes([u_val]) * (8 * 8) + bytes([v_val]) * (8 * 8)
        )
    path.write_bytes(b"YUV4MPEG2 W16 H16 F15:1 Ip A1:1 C420jpeg\n" + b"".join(frames))


@unittest.skipUnless(EXAMPLES_DIR.is_dir(), "examples directory not present in isolated test copy")
class StarterExamplesTests(unittest.TestCase):
    def test_help_shows_gpio_default_and_64x64_options(self):
        for name in ("01_pixel_buffer.py", "02_draw_and_text.py", "03_shader.py", "04_video.py"):
            with self.subTest(script=name):
                res = _run_script(EXAMPLES_DIR / name, "--help")
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn("default: 64", res.stdout)
                self.assertIn("--gpio", res.stdout)
                self.assertIn("--offscreen", res.stdout)
                self.assertIn("-f, --fps", res.stdout)
                self.assertIn("-b, --brightness", res.stdout)
                self.assertIn("--pwm-bits", res.stdout)
                self.assertIn("--pio-oe", res.stdout)
                if name in ("03_shader.py", "04_video.py"):
                    self.assertIn("--fxaa", res.stdout)

    def test_01_pixel_buffer_offscreen(self):
        with tempfile.TemporaryDirectory() as td:
            snap = Path(td) / "plasma.png"
            args = ["--offscreen", "--seconds", "0.15", "-f", "60", "-b", "100",
                    "--pwm-bits", "10", "--pio-oe",
                    "--output-mode", "row-major", "--panel-order", "bgr", "--mapping", "flip"]
            if h.capabilities().get("png"):
                args += ["--snapshot", str(snap)]
            res = _run_script(EXAMPLES_DIR / "01_pixel_buffer.py", *args)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("Display: 64x64 (1x1 panels of 64x64)", res.stdout)
            self.assertIn("10b | pio-oe", res.stdout)
            self.assertIn("Common options:", res.stdout)
            self.assertIn("--gpio (default)", res.stdout)
            self.assertIn("submitted=", res.stdout)
            if h.capabilities().get("png"):
                self.assertTrue(snap.is_file() and snap.stat().st_size > 0)

    def test_02_draw_and_text_offscreen(self):
        with tempfile.TemporaryDirectory() as td:
            snap = Path(td) / "draw.png"
            args = ["--offscreen", "--seconds", "0.15", "--text", "TEST"]
            if h.capabilities().get("png"):
                args += ["--snapshot", str(snap)]
            res = _run_script(EXAMPLES_DIR / "02_draw_and_text.py", *args)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("Display: 64x64 (1x1 panels of 64x64)", res.stdout)
            self.assertIn("Common options:", res.stdout)
            self.assertIn("submitted=", res.stdout)
            if h.capabilities().get("png"):
                self.assertTrue(snap.is_file() and snap.stat().st_size > 0)

    def test_03_shader_offscreen(self):
        if not (h.capabilities().get("shader") and os.environ.get("HUB75_TEST_GPU") == "1"):
            return
        with tempfile.TemporaryDirectory() as td:
            snap = Path(td) / "shader.png"
            args = ["--offscreen", "--seconds", "0.25", "--pwm-bits", "9", "--fxaa"]
            if h.capabilities().get("png"):
                args += ["--snapshot", str(snap)]
            res = _run_script(EXAMPLES_DIR / "03_shader.py", *args)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("Display: 64x64 (1x1 panels of 64x64)", res.stdout)
            self.assertIn("9b | fxaa", res.stdout)
            self.assertIn("submitted=", res.stdout)
            if h.capabilities().get("png"):
                self.assertTrue(snap.is_file() and snap.stat().st_size > 0)

    @unittest.skipUnless(h.capabilities().get("video"), "video support not compiled")
    def test_04_video_offscreen_and_crt(self):
        with tempfile.TemporaryDirectory() as td:
            clip = Path(td) / "clip.y4m"
            _write_y4m_clip(clip)
            snap = Path(td) / "video.png"
            args = [str(clip), "--offscreen", "-W", "64", "-H", "32", "--preserve-aspect", "--seconds", "0.2"]
            if h.capabilities().get("png"):
                args += ["--snapshot", str(snap)]
            res = _run_script(EXAMPLES_DIR / "04_video.py", *args)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("submitted=", res.stdout)
            if h.capabilities().get("png"):
                self.assertTrue(snap.is_file() and snap.stat().st_size > 0)

            if h.capabilities().get("shader") and os.environ.get("HUB75_TEST_GPU") == "1":
                crt_res = _run_script(
                    EXAMPLES_DIR / "04_video.py", str(clip),
                    "--offscreen", "--crt", "--fxaa", "--pwm-bits", "10", "--preserve-aspect", "--seconds", "0.25",
                )
                self.assertEqual(crt_res.returncode, 0, crt_res.stdout + crt_res.stderr)
                self.assertIn("10b | fxaa", crt_res.stdout)
                self.assertIn("submitted=", crt_res.stdout)

            bad_fxaa = _run_script(EXAMPLES_DIR / "04_video.py", str(clip), "--offscreen", "--fxaa")
            self.assertEqual(bad_fxaa.returncode, 2)
            self.assertIn("--fxaa requires", bad_fxaa.stderr)

    def test_quickstart_and_compat_example_launcher(self):
        res = _run_script(EXAMPLES_DIR / "quickstart.py", "--list")
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        for name in ("01_pixel_buffer.py", "02_draw_and_text.py", "03_shader.py", "04_video.py"):
            self.assertIn(name, res.stdout)

        run1 = _run_script(
            EXAMPLES_DIR / "quickstart.py", "--run", "1", "--",
            "--offscreen", "--seconds", "0.1",
        )
        self.assertEqual(run1.returncode, 0, run1.stdout + run1.stderr)
        self.assertIn("submitted=", run1.stdout)

        # python/example.py with no args launches quickstart menu (exits cleanly without GPIO on non-TTY).
        compat = _run_script(PACKAGE_DIR / "example.py")
        self.assertEqual(compat.returncode, 0, compat.stdout + compat.stderr)
        self.assertIn("01_pixel_buffer.py", compat.stdout)


if __name__ == "__main__":
    unittest.main()
