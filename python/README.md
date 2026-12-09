# hub75gpu Python API

A thin, typed CPython interface to the native HUB75 renderer (**ABI 8**,
`hub75-runtime-8`). Python describes content; C owns rendering, animation, frame
queues, RGB-to-BCM conversion and GPIO. Shader rendering stays in OpenGL ES,
video decoding stays in FFmpeg. There are no Python callbacks on native playback
threads.

**Status:** implementation/validation preview, not a hardware-qualified production
release. Supported build target: regular GIL-enabled CPython 3.10+ on Linux,
initially Pi 5/aarch64. The pin-free suite also supports Linux development without
a panel. Pi 3/4, armv7, other Python versions and electrical timing require their
own validation. Free-threaded Python and subinterpreters are explicitly rejected.

## Installation

From the repository root, in a virtual environment:

```sh
sudo apt install build-essential pkg-config python3-dev python3-venv \
    libpng-dev libjpeg-dev libegl-dev libgles-dev libgbm-dev \
    libavcodec-dev libavformat-dev libavutil-dev libswscale-dev
python3 -m venv .venv
. .venv/bin/activate
python -m pip install ./python       # auto-detects GPU+FFmpeg, falls back to CPU
python -m hub75gpu --doctor
```

Optional native image/font dependencies: `libpng-dev`, `libjpeg-dev`. Capabilities
report whether PNG, JPEG and PNG-based SDF text were compiled. NumPy and Pillow
are optional Python integrations, not installation requirements.

To force a specific backend (for example, CPU-only without GLES/FFmpeg, or strict
GPU failure if a library is missing):

```sh
HUB75_BACKEND=cpu python -m pip install --no-cache-dir --force-reinstall ./python
HUB75_BACKEND=gpu python -m pip install --no-cache-dir --force-reinstall ./python
```

Select **one** backend per installed extension/process. The CPU package neither
links nor imports GPU/FFmpeg libraries. `shader`/`video` capabilities describe
compiled support, not whether a compatible render node/driver is accessible.
GPU methods on a CPU installation raise `UnsupportedError`.

Setuptools/PEP 517 invokes the root Makefile. The selected renderer is bundled in
`hub75gpu/.libs/`; the extension has `$ORIGIN/.libs` RUNPATH. Import works outside
the checkout without `LD_LIBRARY_PATH`. This bundles our renderer, **not** its
system PNG/JPEG/GPU/FFmpeg dependencies. Platform wheels are not claimed to be
manylinux-portable. Verify system dependencies and redistribution licenses before
publishing wheels; no fonts, shaders or large media assets are bundled.

Build options:

- `HUB75_BACKEND=auto|cpu|gpu` (`auto` by default: enables `gpu` when GLES/EGL/GBM
  and FFmpeg `pkg-config` packages are installed, otherwise falls back to `cpu`).
- `HUB75_BUILD_JOBS=2` controls native build concurrency.
- `HUB75_CFLAGS_CPU=...` opts into target-specific native flags. The default avoids
  blindly using `-march=native` in distributable wheels; normal native optimization
  and architecture-supported NEON paths remain enabled.
- `HUB75_SYSTEM_LIBDIR=/absolute/path` selects explicitly managed matching native
  libraries instead of bundling them. `HUB75_BACKEND` still selects the library.
  The path becomes RUNPATH. ABI is checked before any legacy by-value API table
  could be used. Use `make install-cpu` or `make install` to install matching
  native headers and `rpihub75.pc` / `rpihub75_gpu.pc` metadata. Do not mix
  independently built same-symbol backends.

```sh
python -m pip install build
python -m build python                               # sdist and platform wheel
python -m pip install python/dist/hub75gpu-*.whl
```

The sdist includes native source/headers/Makefile; rebuilding does not require a
checkout. `make -C python` is an in-place development convenience and requires
setuptools; the obsolete capsule extension and distutils fallback were removed.

## Starter Examples (`python/examples/`)

For small, copy-pasteable starter scripts (defaulting to `-W 64 -H 64 --gpio`, with
`--offscreen` to run without panels), see
[`examples/README.md`](examples/README.md) or run the guided launcher:

```sh
python3 python/examples/quickstart.py
python3 python/examples/01_pixel_buffer.py   # bytearray / NumPy / Pillow -> upload_frame()
python3 python/examples/02_draw_and_text.py  # Native DrawList + scrolling SDF text
python3 python/examples/03_shader.py         # GLSL shader + FXAA + live text overlay
python3 python/examples/04_video.py clip.mp4 --crt --preserve-aspect
```

## Safe first frame (no GPIO)

```python
import hub75gpu as h

config = h.DisplayConfig(width=64, height=64, offscreen=True)
config.validate()  # or h.validate_config(config); pure preflight check, no buffers
with h.Display(config) as display:
    with display.frame(timeout=0.1) as frame:
        frame.clear((0, 0, 0))
        frame.rect(4, 4, 20, 20, (0, 120, 255))
        frame.circle(44, 32, 12, (255, 220, 40), filled=True)
        frame.line(0, 0, 63, 63, (255, 80, 20), antialias=True)
    rgba = display.snapshot()  # top-down, tightly packed RGBA8 copy
    display.save_snapshot("frame.png")  # requires libpng
    print(display.stats())
```

Import, `DisplayConfig.validate()`, `validate_config()`, `DisplayConfig.weighted_plan()`,
and `Display(config)` construction do not touch GPIO, install signals, lock process
memory, change governors or disable RT throttling. `start()`/context entry activates
the selected backend. For actual hardware, explicitly set `offscreen=False`,
configure the topology, arrange device permissions, and verify wiring **before**
starting:

```python
config = h.DisplayConfig(
    width=128, height=128, panel_width=64, panel_height=64,
    ports=2, chains=2, bit_depth=48, fps=120,
    brightness=200, offscreen=False,
)
```

Physical dimensions must match panel dimensions × chains/ports. Panels have
32/64 rows; bit depth is 32–64 and divisible by eight; FPS is 1–200; brightness is
0–254. Queue depth is a power of two (1–32 offscreen, at least 2 physical).
Float settings must be finite; invalid integer ranges are rejected, not truncated.
`Mapping.U` is reserved: the unsafe legacy U mapper is not supported for physical
runtime output. Flip/mirror mappings (`Mapping`) and panel color order
(`PanelOrder`) are supported.

### Weighted BCM, preflight planning & per-panel calibration (Pi 5 RIO)

In Python `DisplayConfig`, `output_mode=OutputMode.EQUAL_SLOT` remains the default
for API backward compatibility (while `python -m hub75gpu` defaults to
`weighted-bcm-plane-major`, matching `example_runtime`). Available `OutputMode`
and `ColorCurve` enums:

- `OutputMode.EQUAL_SLOT`
- `OutputMode.WEIGHTED_BCM` (row-major)
- `OutputMode.WEIGHTED_BCM_PLANE_MAJOR` (plane-major)
- `ColorCurve.CIE` (weighted default) / `ColorCurve.GAMMA`

```python
config = h.DisplayConfig(
    width=192, height=192, panel_width=64, panel_height=64,
    ports=3, chains=3,
    output_mode=h.OutputMode.WEIGHTED_BCM_PLANE_MAJOR,
    pwm_bits=11, pwm_lsb_ns=130, color_curve=h.ColorCurve.CIE,
    brightness=64, frame_pause_us=0,
    rt_sched=True, pio_oe=False, video_record=False, auto_trim_dark=True,
    # Optional per-panel calibration (up to 4 panel types, up to 16 active panels):
    panel_scales=((1.0, 1.0, 1.0), (0.95, 1.0, 0.92)),
    panel_offsets=((0, 0, 0), (1, 0, -1)),
    panel_types=(0, 0, 0, 1, 1, 1, 0, 0, 0),
    queue_depth=4, offscreen=True,  # change only after verifying physical wiring
)
plan = config.weighted_plan()
# {'active_bits': 8, 'effective_drive': ..., 'max_lut_value': ...,
#  'est_cycle_us': ..., 'est_refresh_hz': ...}
```

- `config.weighted_plan()` computes the active bit count, effective linear drive,
  maximum LUT value, estimated cycle time (`est_cycle_us`), and estimated refresh
  rate (`est_refresh_hz`) without allocating buffers or opening GPIO.
- `pwm_bits` accepts 1–11; it does not change the meaning of `bit_depth`.
  Brightness 0–254 scales linear drive after the curve. `dither=0` (default)
  leaves spatial dithering off; `dither=1..10` enables cached fixed-pattern spatial
  noise for dark source channels. Temporal `quant_dither` is equal-slot only.
- `video_record=True` splits/interleaves MSB planes into evenly-weighted
  sub-frames for flicker-free camera recording (weighted modes only).
- `auto_trim_dark=True` trims guaranteed-zero upper bitplanes at low brightness
  with duty compensation to raise refresh rate (weighted modes only).
- `pio_oe=True` enables Pi 5 RP1 PIO DMA hardware-timed `PIN_OE` pulses via
  `/dev/pio0` (weighted modes only). `rt_sched=True` enables best-effort
  `SCHED_FIFO` + `mlockall` on the weighted GPIO scanner.
- `panel_scales` (sequence of `(r, g, b)` float scales), `panel_offsets` (sequence
  of `(r, g, b)` int offsets), and `panel_types` (per-panel type indices in
  `ports * chains` order) configure multi-batch panel color calibration.

With `offscreen=False`, weighted output requires Pi 5 RIO and queue depth at
least 2. Unsupported models raise `UnsupportedError` at start/context entry,
not a fallback to another scanner. Offscreen weighted sessions work on any
host and produce RGBA snapshots, not simulated panel exposure.

Only one active physical runtime session is allowed per process. Cooperating
processes also use the advisory lock `/tmp/rpi-hub75-rio-scope.lock`. Multiple
isolated offscreen CPU sessions are allowed. At most one EGL shader session runs
per process. Physical GPIO scanners **always require effective affinity exactly
`{3}`**, enforced in native C. There is no CPU-selection setting (`gpio_cpu` and
`--gpio-cpu` are rejected). Launch physical runs with:

```sh
taskset -c 0-2 env PYTHONPATH=python python3 -m hub75gpu ...
```

Offscreen, import, validation, and `weighted_plan()` do not request affinity and
work normally on hosts without CPU3.

**ABI:** embedding runtime ABI is **8** (build identity `hub75-runtime-8`).
Rebuild native clients and Python extensions together; mismatched ABIs are
rejected at import before any table-by-value use. Do not inherit live native
handles across `fork()`; use multiprocessing `spawn` and construct resources in
the child.

## Lifecycle, backpressure and errors

- `Display` is one-shot: `CREATED` → `RUNNING` → `STOPPING`/`STOPPED` → `CLOSED`.
  `close()` is idempotent. `display.config` is read-only and `display.state`
  provides lock-free lifecycle observation.
- `request_stop()` is nonblocking. `wait(timeout)` joins output workers after a
  stop request. `close(timeout)` requests stop and joins before revoking leases.
- Timeouts are nonnegative seconds or `None`. Waits poll in native slices of at
  most 50 ms and check Python signals while releasing the GIL.
- A frame is a one-shot, thread-affine producer transaction. Successful context
  exit submits once; exceptional exit cancels. `submit()`/`cancel()` can also be
  explicit. Nested frames and manual drawing during playback are rejected.
- `display.upload_frame(data, *, format="RGBA", row_stride=None, timeout=None)`
  acquires, uploads a full RGB/RGBA frame (skipping redundant slot `memset`),
  and submits in a single native call — ideal for high-throughput frame streaming.
- `display.try_submit(batch)` drops the incoming frame and returns `False` when
  no slot is immediately available, incrementing `dropped`.
- `flush()` waits for submitted RGBA frames to be consumed (not electrical
  scanout). `snapshot()` flushes and returns a top-down RGBA copy;
  `save_snapshot(path)` writes it as an RGBA PNG (requires libpng).
- Native statuses map to `ValueError`, `TimeoutError`, `OSError`, `MemoryError`,
  `StateError`, `BusyError`, and `UnsupportedError`. `playback.error` /
  `display.error` inspect the latest asynchronous exception without raising it.

## Bulk images, 2D drawing and native-owned views

```python
raw = bytes((10, 20, 30, 255)) * (64 * 64)
image = h.Image(64, 64, raw)
image.save("out.png")                         # requires libpng

with h.Display(config) as display:
    display.upload_frame(raw, timeout=1.0)    # single-call full-frame fast path
    with display.frame() as frame:
        frame.upload(raw)                     # full-frame copy inside a transaction
        frame.blit(image, x=0, y=0)           # source-over composition
        frame.blit(image, x=8, y=8, dst_width=32, dst_height=32,
                   src_rect=(0, 0, 16, 16))   # sub-rectangle + scaling
        frame.blit(image, x=0, y=0, sine=(2.0, 3.0, 1.0))  # 1:1 vertical sine wave
        frame.rect(2, 2, 12, 12, (255, 0, 0, 128))
        frame.circle(32, 32, 10, (0, 255, 0), filled=True)
```

Preferred format is native byte-order RGBA8 (`R,G,B,A`). RGB24 is supported with
`format="RGB"`. Supply a flat contiguous byte buffer or C-contiguous
`height × width × channels` uint8 array. Flat padded buffers may pass explicit
`row_stride`.

```python
with h.Image(64, 64) as image:
    with image.view() as view:                # flat writable uint8 allocation
        view[:] = raw
    flipped = image.transformed(h.Mapping.MIRROR_FLIP)
    copy = image.tobytes()
    # image.numpy() -> optional zero-copy uint8 H×W×4 ndarray
    # image.pillow() -> optional independent Pillow RGBA copy
```

Release **all** memoryviews/NumPy views before upload, readback, drawing,
playback, `save()`, or `close()`. `Image.load(path)` uses compiled native loaders.

## Reusable drawing and bulk geometry

```python
from array import array

batch = h.DrawList().clear((0, 0, 0))
batch.lines_buffer(array("f", [0, 0, 63, 63, 0, 63, 63, 0]), (255, 100, 20))
batch.points_buffer(array("f", [5, 6, 7, 8]), (0, 255, 80))
batch.rect(2, 2, 10, 10, (255, 255, 0, 128))
batch.circle(32, 32, 12, (0, 200, 255), filled=False)
batch.polygon(((0.1, 0.1), (0.4, 0.1), (0.2, 0.4)), (60, 100, 255))
batch.gradient(((0, 0), (1, 0), (1, 1), (0, 1)), (0, 0, 60), (80, 0, 0),
               direction=h.GradientDirection.DIAGONAL, easing=h.Easing.OUT_QUAD)

with h.Display(config) as display:
    with display.frame() as frame:
        frame.draw(batch)                     # replay in C, not Python tuple iteration
```

Bulk geometry uses aligned C-contiguous native float32 Nx4 lines or Nx2 points
(max 65,535 rows, integer-valued coordinates in `[0, 65535]`). `replace=True`
atomically replaces an existing list at a frame boundary; `reset()` clears
retained commands while keeping capacity.

## 3D, transforms, materials, lights & debug controls

```python
scene = h.Scene3D(ambient=(0.2, 0.2, 0.2))
scene.zbuffer_enabled = True                  # default True
mesh = h.Mesh.cube()
mesh.set_color((255, 120, 30))
# Or per-face/per-edge RGB colors (uint8 Nx3 buffer or sequence of (r, g, b)):
# mesh.set_colors([(255, 0, 0), ...])
mesh.specular_strength = 0.4
mesh.specular_shininess = 32
instance = scene.add(mesh, angular_velocity=(0.3, 0.7, 0))
instance.angular_velocity = (0.5, 0.2, 0.0)   # read/write per-instance spin

light = scene.directional_light((-1, -1, -1), shadows=True)
light.set_pose((2, 3, 2), (0, 0, 0))          # aim light from position to target
light.intensity = 0.8                         # individual properties or light.set(...)
light.shadow_zoom = 1.2                       # also: direction, color, casts_shadows, shadow_enabled

# Scene debug overlays and deferred shadow-map PNG capture (thread-safe):
# scene.set_debug_checker(True, tile_px=8, strength=0.3, color=(255, 0, 255))
# scene.set_debug_shadow_vis(True, light=light, strength=0.5)
# scene.dump_shadowmap(light, "shadowmap.png")

camera = h.Camera(aspect=1)
batch = h.DrawList().clear().render(scene, camera)

with h.Display(config) as display:
    playback = display.play(batch)            # native animation, no Python frame loop
    playback.ready(2)
    instance.transform.position = (0.2, 0, 0)
    playback.stop(2)
```

Primitive names: `cube`, `tetrahedron`, `octahedron`, `pyramid`, `cylinder`,
`sphere`, `torus`, `plane`. `Mesh(vertices, edges=..., faces=...)` copies
contiguous native float32 Nx3 vertices and uint32 Nx2/Nx3 indices (automatically
computing unit face normals). `scene.set_transforms(float32_Nx9)` atomically
updates every instance's position, Euler rotation, and nonzero scale.
`camera.project(transform)` returns the native column-major 16-float matrix.

`Instance` and `Light` are owner-retaining ID handles, not pointers into
reallocating arrays. Scenes retain meshes/transforms; draw lists retain
scene/camera/image/text; text retains its font.

## Autonomous shader, video and scrolling SDF text

```python
with h.Display(config) as display:
    playback = display.play_shader("shaders/cartoon.glsl", time_scale=0.5, fxaa=True)
    playback.ready(10)                        # report EGL/compiler initialization errors
    # playback.pause(); playback.resume()
    playback.wait()                           # interruptible until stop/error
```

Shader files use Shadertoy-style `mainImage`, `mediump float` precision,
`iResolution`, `iTime`, `iGlobalTime`, `iTimeDelta`, `iFrame`, four `iChannel`
samplers (`name.channel0` … `name.channel3`), and `iChannelResolution[4]`.
Pass `fxaa=True` to enable native GPU FXAA post-processing at display resolution.

```python
with h.Display(config) as display:
    video = display.play_video("local.mp4", loop=False, time_scale=1)
    video.ready(5)
    video.wait()                              # EOF drains delayed decoder frames
```

Only regular local files are supported; URLs/network/device streams are deferred.
Set `video_preserve_aspect=True` in `DisplayConfig` for centered black letterbox/
pillarbox bars (default `False` stretches to fill). `time_scale` accepts `0.001..100`.

### SDF fonts & text overlays

```python
base_font = h.Font("assets/roboto", size=16)  # external metrics.csv + glyph PNGs
big_font = base_font.scaled(24)               # independent scaled copy
print(big_font.line_height)

text = h.Text(base_font, "NATIVE SCROLL", position=(64, 4), speed=20,
              direction=(-1, 0), color=(255, 80, 20))
text.sine = (2, 3, 1)                         # frequency, amplitude, phase speed
text.outline_width = 0.1
text.outline_smooth = 0.05
text.outline_color = (0, 0, 0, 255)
text.glow_radius = 0.25
text.glow_color = (255, 160, 40, 180)
text.softness = 0.05
text.valign = h.TextVAlign.TOP                # BASELINE | TOP | BOTTOM
text.orientation = h.TextOrientation.HORIZONTAL  # HORIZONTAL | VERTICAL
print(text.dimensions, text.line_extents)     # (w, h) and (top, bottom, height)

overlay = h.DrawList().text(text)
with h.Display(config) as display:
    playback = display.play_shader("shaders/cartoon.glsl", fxaa=True, overlay=overlay)
    playback.ready(10)
    text.text = "LIVE UPDATE"                 # read/write property (alias: text.set_text())
    playback.stop(2)
```

The same overlay works for video (`play_video(..., overlay=overlay)`) and manual/
retained CPU scenes. Layout/rasterization is cached until content/style changes.
Text currently supports ASCII glyph atlases, not general Unicode shaping; nonzero
text rotation raises `UnsupportedError`.

## CLI (`python -m hub75gpu`)

`python -m hub75gpu` mirrors `example_runtime` CLI options and defaults:
**`--gpio` is the default** (pass `--offscreen` to render without opening GPIO),
default brightness is `200`, default `--seconds` is `forever`, default
`--warmup` is `50`, and default `--demo` is `lines`.

Key options (run `python3 -m hub75gpu -h` for common options or `--help-all` for
the full option reference):

- **Output & topology:** `--gpio` (default), `--offscreen`,
  `--output-mode plane-major|row-major|equal-slot` (default: `plane-major`),
  `-W`/`--width`, `-H`/`--height`, `--panel-width`, `--panel-height`,
  `-c`/`--chains`, `-p`/`--ports` (omitted chains/ports are inferred from panel
  size; non-divisible dimensions are rejected), `-f`/`--fps`, `--bit-depth`,
  `--queue-depth`, `-b`/`--brightness 0..254` (default `200`), `--pwm-bits`,
  `--pwm-lsb-ns`, `--frame-pause-us`, `--color-curve cie|gamma`, `--gamma`,
  `-d`/`--dither 0..10`, `--temporal-dither` (equal-slot only),
  `--tone-mapping`, `--tone-level`, `--panel-order`, `--mapping`, `--no-rt`,
  `--pio-oe`, `--camera-mode`, `--auto-trim-dark`.
- **Content & media:** `-i`/`--file PATH` (case-insensitive extension dispatch:
  `.glsl`/`.frag`/`.fs` shaders vs `.mp4`/`.m4v`/`.mkv`/`.webm`/`.mov`/`.avi`/`.mpg`/`.mpeg`/`.ts`/`.y4m`
  videos), `--fxaa`, `--bloom N`, `--bloom-threshold N`, `-s`/`--speed 0.001..100`,
  `-l`/`--loop`, `--preserve-aspect`, `--video-shader PATH`,
  `--demo lines|scene|upload` (default: `lines`), `--retained`, `--shadows`,
  `--lines N`, `--seconds N|-1|forever` (default: `forever`), `-n`/`--frames N`,
  `--warmup N` (default: `50`), `-o`/`--dump-rgba PATH`.
- **Composable text overlays + live stdin:** `-t`/`--text TEXT` (`-` reads
  nonblocking blank-line-delimited records from stdin), `--font DIR`,
  `--text-size`, `--text-position X:Y`, `--text-y`, `--text-direction X:Y`,
  `--text-speed`, `--text-color`, `--text-weight`, `--text-tracking`,
  `--text-outline-color`, `--text-outline-width`, `--text-style`,
  `--text-sine`, `--text-no-wrap`. Composited over any background (CPU, scene,
  upload, shader, video, or standalone black).
- **Live dashboard:** `-v`/`--verbose` renders a 500 ms status dashboard to
  stderr (TTY alternate-screen with fixed 16-color palette and `NO_COLOR`/narrow
  clipping support, or plain redirected snapshots).

Example offscreen shader + FXAA + text overlay with live dashboard:

```sh
PYTHONPATH=python python3 -m hub75gpu --offscreen \
  -i shaders/cartoon.glsl --fxaa -s 0.75 \
  --font assets/roboto -t "HELLO HUB75" --text-speed 24 -v --seconds 5
```

For a verified Pi 5 physical panel setup (keep producers off CPU3):

```sh
taskset -c 0-2 env PYTHONPATH=python python3 -m hub75gpu \
  -i /path/to/clip.mp4 -l --seconds 30 \
  --output-mode plane-major --pwm-bits 11 --pwm-lsb-ns 130 \
  --color-curve cie -b 64 --preserve-aspect
```

## Statistics, testing and migration

`display.stats()` returns a `DisplayStats` dictionary with keys:

- Counters: `submitted`, `consumed`, `mapped`, `scanned`, `dropped`
- Timings (ns): `queue_wait_ns`, `render_ns`, `map_ns`, `copy_ns`, `scan_ns`,
  `latency_ns`, `latency_total_ns`
- State & hardware status: `queue_occupancy`, `state` (`DisplayState`),
  `playing`, `paused`, `ready`, `rt_active`, `mem_locked`, `pio_oe_active`,
  `active_pwm_bits`, `pio_dma_xfers`, `pio_dma_underruns`

Full BCM scan count is not content FPS. See `benchmarks/benchmark.py` and
`VALIDATION.md`.

```sh
make test test-runtime-cli                      # native + CLI, no GPIO
PYTHONPATH=python python3 -X faulthandler -m unittest discover -s python/tests -v
HUB75_TEST_GPU=1 PYTHONPATH=python python3 -X faulthandler -m unittest discover -s python/tests -v
python3 python/tests/clean_install.py --backend cpu
python3 python/tests/clean_install.py --backend gpu
```

EGL tests require `HUB75_TEST_GPU=1` and do not activate GPIO. Hardware output
tests live in `tests/hardware_smoke.py` and require explicit opt-in plus
acknowledged panel topology; they are never discovered by the normal unit suite.
