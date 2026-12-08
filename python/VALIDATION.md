# Implementation and validation record

This is an implementation preview, not production or electrical qualification.
All local validation below is **pin-free**. No GPIO session has been activated.
The phase-by-phase design and proposed release gates are in `../python-plan.md`
in the checkout (that planning document is not the installed API reference).

## Implemented scope

| Plan phase | Implementation |
| --- | --- |
| 0: inventory/baseline | Native ownership/lifecycle audit; additive runtime contract; C reference/demo and matched benchmark tooling. |
| 1: safe runtime | Recoverable one-shot lifecycle, tracked native workers, cancellation/deadlines, bounded queues, retained resources, cache cleanup, hardware exclusivity and opt-in activation. Both scanner generations retain slots through complete scans. |
| 2: Python vertical slice | Module-local, GC-aware heap types; immutable validated configuration; display/frame context managers; native exception translation; synchronous RGB/RGBA uploads; CPU-default packaging. |
| 3: performance API | Native draw lists and bulk geometry/transform/image operations; scene/camera/mesh/material/light wrappers; image mappings and pinned writable buffers; nonblocking submission; coarse stage/queue statistics. |
| 4: autonomous content | Native retained/scene/text animation and playback controls, local video timestamp pacing and looping, recoverable shaders with four texture channels, native CPU overlays, serialized live updates. |
| 5: release tooling | Private/system linkage, ABI/build/capability checks, wheel/sdist checks, stubs, CLI/examples/migration documentation, opt-in hardware smoke test, benchmarks, sanitizer CI and offscreen soak tooling. Hardware/release acceptance remains pending below. |
| ABI 8 parity (Phases 1–4) | Z-buffer TLS fix & custom mesh face normals; `play_shader(..., fxaa=...)` & `validate_config()`; per-panel calibration & `weighted_plan()`; single-call `display.upload_frame()` fast path; full SDF font/text effects (`Font.scaled()`, `line_height`, glow/outline/softness/valign/orientation/`line_extents`); 3D parity (`Mesh.set_colors()`, `zbuffer_enabled`, `Instance.angular_velocity`, `Light` properties/`set_pose()`, debug overlays, deferred `dump_shadowmap()`); 2D `rect()`/`circle()`/`blit(src_rect=..., sine=...)`, `Image.save()`/`Display.save_snapshot()`; full `python -m hub75gpu` CLI parity with `example_runtime` (including `-v` live dashboard, composable text overlays, and nonblocking `-e -` stdin streaming). |

### Ownership and isolation

- A `Display` owns native workers/queues; native worker graphs contain no Python
  references or callbacks. Python waits and substantial native calls release the GIL.
- Frame slots are thread-affine transactions, not exported writable buffers.
  Submission/cancellation returns each lease once. Close timeout preserves live
  resources for retry; lock-free state observation does not undo that timeout.
- Scenes retain meshes/transforms; text retains fonts; batches/playback retain
  their dependencies. Closing a Python wrapper cannot invalidate those graphs.
- Image memoryviews retain the exporter/allocation; exported images reject close
  and incompatible rendering/upload until all views are released.
- One coarse resource lock serializes native rendering and property updates at
  frame boundaries. GPIO does not acquire that lock. Fine-grained lock-free
  mutation and multiple physical/EGL sessions are not promised.
- Imports/construction do not install signal handlers, open GPIO, set RT policies,
  lock process memory, or tune host-wide settings.

## Mandatory CPU3 affinity & ABI 8 (`hub75-runtime-8`)

Physical scanner affinity is enforced in native startup (`h75_gpio_affinity_require`)
for the embedding runtime and legacy entry points; CPU-selection configuration
(`gpio_cpu` / `--gpio-cpu`) is rejected explicitly. No producer, import,
validation, `weighted_plan()`, or offscreen path is pinned.

Embedding runtime ABI is **8** (`HUB75_RUNTIME_ABI 8u`, build identity
`hub75-runtime-8`). Mismatched ABI libraries (e.g. ABI 4 or ABI 7 via `LD_PRELOAD`)
are rejected at import before any config/table-by-value use.

## Local environment

Linux aarch64, Raspberry Pi 5-class host; GCC 14; regular CPython 3.13.5.
GPU/FFmpeg/libpng/libjpeg development libraries are available. Headless EGL
tests require the explicit `HUB75_TEST_GPU=1` opt-in and are separate from GPIO
tests. Note: `pip`, PyPA `build`, `mypy`, `numpy`, and `Pillow` are not installed
in the system Python on this host; `setuptools 78.1.1` and `wheel 0.45.1` are
installed and used to verify PEP 517 (`setuptools.build_meta`) wheel and sdist
builds directly.

## Reproducible checks

```sh
# Never opens GPIO. Includes scanners operating against anonymous RAM only.
make -j2 all example-runtime
make test test-runtime-cli

UBSAN_OPTIONS=halt_on_error=1 ASAN_OPTIONS=detect_leaks=1 \
make BUILD=debug BUILDDIR=build/runtime-asan \
  LIB_NO_GPU=build/runtime-asan/librpihub75_dbg.so \
  EXTRA_CFLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer' \
  LDFLAGS='-fsanitize=address,undefined' test-runtime && rm -rf build/runtime-asan

(cd python && HUB75_BACKEND=gpu python3 setup.py build_ext --inplace)
HUB75_TEST_GPU=1 PYTHONPATH=python python3 -X faulthandler -m unittest discover -s python/tests -v

# With pip + build installed:
python3 python/tests/clean_install.py --backend cpu
python3 python/tests/clean_install.py --backend gpu

# Matched C vs Python benchmarks (against exact bundled library):
PYTHONPATH=python python3 python/benchmarks/build_reference.py
PYTHONPATH=python python3 python/benchmarks/benchmark.py --workload lines --compare-unbatched
PYTHONPATH=python python3 python/benchmarks/benchmark.py --workload upload --width 64 --height 64 --upload-method both
PYTHONPATH=python python3 python/benchmarks/benchmark.py --workload upload --width 512 --height 512 --upload-method both
PYTHONPATH=python python3 python/benchmarks/benchmark.py --workload scene
PYTHONPATH=python python3 python/benchmarks/benchmark.py --workload text --font assets/roboto
```

## Results (ABI 8 verification — 2026-12-06)

- **Native build & unit suites (`make -j2 all example-runtime && make test test-runtime-cli`):**
  Passed with zero warnings (`-Wall -Wextra -Wpedantic -Wconversion -Wdouble-promotion`):
  all C unit suites (dashboard metrics, GPIO affinity fake-syscall, GPIO RT/mlock/pause
  fake-syscall, PIO OE fake-device, legacy lifecycle, weighted BCM/RIO, runtime/queue,
  bilinear sampler) and **49** `example_runtime` CLI tests (`OK (skipped=3)` without
  `H75_TEST_GPU=1`).
- **Native ASan + UBSan (`UBSAN_OPTIONS=halt_on_error=1 ASAN_OPTIONS=detect_leaks=1`, `test-runtime`):**
  Passed cleanly with zero errors and zero memory leaks across all runtime, queue,
  panel calibration, weighted BCM, and fake-GPIO/affinity tests.
- **GPU-enabled Python suite (`HUB75_TEST_GPU=1`):**
  **101 tests run, 3 skipped, OK** (skips: 1 CPU-only unsupported-media case on GPU
  build + 2 optional NumPy/Pillow cases). Covers ABI 8 / ABI 7 rejection, offscreen
  affinity guard, all Phase 1–2 APIs, EGL shaders + FXAA, FFmpeg video, SDF text
  effects, and 19 Phase 3 CLI tests (including PTY dashboard restore/`NO_COLOR`/narrow
  clipping, redirected dashboard, composable text overlays, and nonblocking `-e -`
  stdin streaming).
- **PEP 517 wheel + sdist clean verification (`setuptools.build_meta` + fresh venvs outside checkout):**
  `pip` and PyPA `build` are not installed on this host, so `clean_install.py` could
  not be invoked directly; instead, equivalent PEP 517 `build_sdist` + `build_wheel`
  artifacts, out-of-checkout sdist extraction and wheel rebuild, `$ORIGIN/.libs`
  RUNPATH verification, CPU zero-GPU-linkage / `/proc/self/maps` verification, ABI 4
  `LD_PRELOAD` rejection, and fresh-venv out-of-checkout test suites were verified
  for both backends:
  - `cpu/wheel`: **101 tests, OK (skipped=15)** (`librpihub75.so` only; no EGL/GLES/GBM/FFmpeg linked or mapped).
  - `cpu/sdist` (rebuilt from extracted sdist outside checkout): **101 tests, OK (skipped=15)**.
  - `gpu/wheel`: **101 tests, OK (skipped=10)** (`librpihub75_gpu.so` only; EGL opt-in off).
  - `gpu/sdist` (rebuilt from extracted sdist outside checkout): **101 tests, OK (skipped=10)**.
- **Type stub parity (`python/hub75gpu/__init__.pyi`):**
  Verified via AST + runtime signature checks across all `__all__` exports,
  `DisplayConfig` fields, `Capabilities`, `WeightedPlan`, and `DisplayStats` keys
  (`mypy` is not installed on this host).
- **ThreadSanitizer:** Not claimed (kernel 47-bit VMA layout unsupported by installed TSan runtime).

### Matched offscreen measurements (ABI 8)

All runs link the exact same GPU-profile package native library
(`python/hub75gpu/.libs/librpihub75_gpu.so`, `hub75-runtime-8`), equal-slot
offscreen mode, queue depth 4, bit depth 64, and target FPS 120. Each entry is
the median of 3 matched C/Python runs after warmup. Manual cases are unpaced and
checked for bit-for-bit SHA-256 RGBA output parity. Text uses `assets/roboto`;
shader/video cases use generated temporary fixtures. These are content/queue
measurements, **not panel refresh rates**.

| Workload | Dimensions | C frames/s | Python frames/s | Median regression | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| 2,048-line reusable batch | 64×64 | 1,940.74 | 1,858.02 | +5.19% | 7.30× faster than unbatched Python |
| Whole RGBA upload (`upload_frame`) | 64×64 | 239,513.04 | 227,408.09 | +5.05% | `frame.upload()`: 128,198.19 fps (+52.69%) |
| Whole RGBA upload (`upload_frame`) | 512×512 | 1,948.57 | 2,126.50 | **−13.32%** | **Closes previous +15.45% gate miss**; `frame.upload()`: 1,614.20 fps (+17.28%) |
| Filled cube (tiny) | 64×64 | 62,599.87 | 48,082.26 | +22.60% | ~16.0 µs C vs ~20.8 µs Python |
| Filled cube with shadow mapping | 128×128 | 220.53 | 219.20 | +0.60% | |
| Cached scrolling SDF text | 64×64 | 22,916.49 | 20,623.43 | +12.03% | ~43.6 µs C vs ~48.5 µs Python |
| Native retained lines | 64×64 | 118.99 | 119.09 | −0.10% | Paced @ 120 FPS |
| Native shader | 64×64 | 118.82 | 119.11 | −0.31% | Paced @ 120 FPS |
| Native shader + FXAA | 64×64 | 119.03 | 118.85 | −0.01% | Paced @ 120 FPS |
| Native looping video | 64×64 | 30.63 | 30.63 | +0.02% | 30 FPS Y4M timestamps |

All manual output SHA-256 hashes match between C and Python. `Display.upload_frame()`
(which skips redundant per-slot `memset` and performs acquire+upload+submit in one
native call) eliminates the prior +15.45% 512×512 upload regression, running
**13.32% faster** than C's `h75_frame_acquire` + `h75_frame_upload` + `h75_frame_submit`
transaction path (and reducing 64×64 tiny-upload overhead from +59.58% down to +5.05%).

### Short resource soaks (prior baseline)

- CPU profile: **332 cycles / 20.03 s**, peak sampled RSS growth ≈0.78 MiB.
- GPU profile with CPU retained content: **333 cycles / 20.08 s**, ≈0.78 MiB.
- GPU profile mixing shader, looping video, uploads and retained scene/text:
  **293 cycles / 20.04 s**, ≈2.86 MiB.

All finished with **4 descriptors and 1 thread**, matching their post-warmup
baselines. These short runs show bounded local behavior only, **not** an
eight-hour leak/deadlock qualification.

## Remaining release gates

- Explicitly authorized panel/HAT wiring/topology validation; output blanking,
  brightness, color order, all ports/chains and long-running physical sessions.
- Scope/logic-analyzer measurements for electrical timing, refresh jitter and
  tearing under CPU/I/O load. Offscreen throughput is not panel refresh rate.
- An eight-hour mixed-workload soak on the agreed deployment configuration.
- Observed CPython 3.10/3.13 CI (`mypy`, `pip` + `build` `clean_install.py`) and
  other supported desktop Linux / Pi 3 / Pi 4 / armv7 builds.
- Wheel redistribution, architecture/runtime dependency and asset license checks
  before publishing platform wheels. No manylinux claim is made.

Unsupported scope remains explicit: free-threaded Python, subinterpreters,
fork-inherited live native handles, multiple simultaneous physical sessions,
multiple EGL shader sessions, physical U mapping, non-ASCII shaping, nonzero
text rotation and network/device media.
