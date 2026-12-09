"""Hardware-free checks: python3 -m unittest discover -s tests -p test_fortunes_script.py."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "fortunes.sh"


class FortunesScriptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.log = self.directory / "args.json"
        self.env = dict(os.environ, PATH=f"{self.directory}:{os.environ['PATH']}",
                        ARGS_LOG=str(self.log))
        self.binary = self.directory / "mock runtime"
        self.binary.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "with open(os.environ['ARGS_LOG'], 'w') as f: json.dump(sys.argv[1:], f)\n"
            "sys.exit(int(os.environ.get('RUNTIME_STATUS', '0')))\n"
        )
        self.binary.chmod(0o755)
        fortune = self.directory / "fortune"
        fortune.write_text("#!/bin/sh\nprintf 'Hello\\n\\nworld!\\n'\n")
        fortune.chmod(0o755)

    def run_script(self, *args, env=None):
        return subprocess.run(
            ["bash", str(SCRIPT), "--binary", str(self.binary), *args],
            cwd=self.directory, env=env or self.env, text=True,
            capture_output=True, timeout=5,
        )

    def test_single_fortune_and_estimated_duration(self):
        result = self.run_script("--once")
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(self.log.read_text())
        self.assertEqual(args[args.index("--text") + 1], "Hello world!")
        expected = (220 + len("Hello world!") * 64 + 69) // 70 + 2
        self.assertEqual(args[-2:], ["--seconds", str(expected)])
        self.assertIn("--text-no-wrap", args)
        # The CLI defaults to unlimited frames but rejects explicit --frames 0.
        self.assertNotIn("--frames", args)
        self.assertNotIn("--file", args)

    def test_media_spaces_and_extra_options(self):
        media = self.directory / "background movie.mp4"
        media.touch()
        result = self.run_script(str(media), "--once", "--duration", "30",
                                 "--", "--offscreen", "--fps", "60")
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(self.log.read_text())
        self.assertEqual(args[args.index("--file") + 1], str(media))
        self.assertIn("--loop", args)
        self.assertIn("--offscreen", args)
        self.assertEqual(args[-2:], ["--seconds", "30"])

    def test_direct_runtime_options_preserve_order_and_spaces(self):
        result = self.run_script("--once", "--brightness", "100", "--fps", "60",
                                 "--font", "font directory with spaces")
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(self.log.read_text())
        index = args.index("--brightness")
        self.assertEqual(args[index:index + 6],
                         ["--brightness", "100", "--fps", "60",
                          "--font", "font directory with spaces"])
        self.assertGreater(index, args.index("--fps"))

    def test_invalid_inputs(self):
        for args in [("--duration", "0"), ("--duration",),
                     ("--file", "missing.glsl"),
                     ("--frames", "10"), ("--", "--frames", "10"),
                     ("-n", "10"), ("--", "-n", "10")]:
            with self.subTest(args=args):
                result = self.run_script(*args)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.log.exists())

    def test_continuous_playback_fetches_new_fortunes(self):
        # Stop deliberately on the third invocation, after two successful runs.
        # This tests the default continuous mode, not just --once.
        (self.directory / "fortune").write_text(
            f"#!{sys.executable}\n"
            "from pathlib import Path\n"
            "p = Path('fortune-count')\n"
            "n = int(p.read_text()) + 1 if p.exists() else 1\n"
            "p.write_text(str(n))\n"
            "print('Fortune number', n)\n"
        )
        self.binary.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "p = Path(os.environ['ARGS_LOG'])\n"
            "runs = json.loads(p.read_text()) if p.exists() else []\n"
            "runs.append(sys.argv[1:])\n"
            "p.write_text(json.dumps(runs))\n"
            "sys.exit(7 if len(runs) == 3 else 0)\n"
        )
        result = self.run_script("--duration", "1", "--brightness", "100")
        self.assertEqual(result.returncode, 7, result.stderr)
        runs = json.loads(self.log.read_text())
        self.assertEqual([args[args.index('--text') + 1] for args in runs],
                         ['Fortune number 1', 'Fortune number 2', 'Fortune number 3'])
        self.assertEqual(result.stderr.count('loading the next fortune'), 2)
        self.assertIn('runtime exited with status 7', result.stderr)

    def test_runtime_failure_stops_loop(self):
        result = self.run_script(env=dict(self.env, RUNTIME_STATUS="7"))
        self.assertEqual(result.returncode, 7)


if __name__ == "__main__":
    unittest.main()
