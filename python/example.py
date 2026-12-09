"""Compatibility launcher and guided quickstart entry point.

- With no arguments: launches the guided starter menu
  (python/examples/quickstart.py).
- With CLI flags: delegates to the full CLI (python -m hub75gpu ...).
"""
from pathlib import Path
import sys

# Do not shadow a clean installed package with an unbuilt checkout package.
if not list((Path(__file__).parent / "hub75gpu").glob("_native*.so")):
    sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).parent.resolve()]

if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.path.insert(0, str(Path(__file__).parent / "examples"))
        from quickstart import main as quickstart_main
        raise SystemExit(quickstart_main())
    from hub75gpu.__main__ import main
    main()
