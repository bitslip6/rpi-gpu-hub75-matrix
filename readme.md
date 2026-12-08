This library implements HUB75 protocol on the rpi5
==================================================

Testing and CI: [test suites, GitHub Actions, and protecting `main`](TESTING.md).

Library for rendering advanced GPU graphics and video on HUB75 panels on Raspberry 5 with a 9600Hz refresh for a single panel. Supports up to 6 chained panels on 3 ports for 18 panels, 384x192 pixels. 64bit BCM for 64 color levels, = 262144 colors. 255 levels of brightness control. GLSL shader support. Many tone mappings and gamma correction combinations are possible for complete HDR image control.

Support for Raspberry Pi 4 is provided with significantly degraded performance. The GPIO rise time on Pi4 is 1.5x slower than Pi5 (24ns vs 16ns) and does not have the ability to force bit settings, only to clear OR enable bit settings. This means it takes 2 operations on Pi4 (1 to set and 1 to clear) vs a single operation on Pi5 (1 to set and clear) and both operations are 1.5x slower. This results in a maximum clock speed of <10Mhz. Unfortunately because of the long "settle" time on the GPIO lines, we can only achieve stable operation of about 1-1.5Mhz. Honestly, just upgrade to a pi5 if frame rate or color performance is important for your project at all. Also 64bit color depth results in significant flickering and brightness control is only available via BCM control.

Support for anti-aliased TTF fonts is coming soon with GPU rendering. This should allow for some nice effects like 120fps floating point sinus text scrollers with fully animated texture maps and nice anti-aliases edges. Support will add an additional external binary dependency to generate the sine distance fields for the fonts with [msdfgen](https://github.com/Chlumsky/msdfgen).

This is loosely based on the work done by hzeller adding HUB75 support to RPI (www.github.com/hzeller/rpi-rgb-led-matrix)
as well as the work of Harry Fairhead documenting the peripheral address space for rpi5(https://www.i-programmer.info/programming/148-hardware/16887-raspberry-pi-iot-in-c-pi-5-memory-mapped-gpio.html). Also thanks to nothings stb image loader library which is used
for loading textures for shaders. https://github.com/nothings/stb/blob/master/stb_image.h

Weighted BCM output (phases 1–4)
------------------------------------
The default remains equal-slot output, with `bit_depth` retaining its existing
32–64 aligned slot-count meaning. New, separate configuration fields are:

| C / Python field | Default | Values |
| --- | --- | --- |
| `output_mode` | `H75_OUTPUT_EQUAL_SLOT` / `OutputMode.EQUAL_SLOT` | equal-slot, weighted BCM row-major, or weighted BCM plane-major |
| `pwm_bits` | 11 | 1–11 |
| `pwm_lsb_ns` | 130 | positive uint32 nanoseconds (1–4294967295) |
| `color_curve` | `H75_COLOR_CIE` / `ColorCurve.CIE` | CIE or GAMMA (uses existing `gamma`) |

The weighted encoder, Pi 5 RIO scanner and frame-delivery path are connected.
Physical output supports Pi 5 RIO only; starting it on other hardware returns
`H75_UNSUPPORTED` (Python `UnsupportedError`) rather than falling back. Physical
weighted queues require a power-of-two depth of at least 2, so the held frame
can remain reserved while a successor is published. Offscreen displays accept
all modes on any host, but only consume/read back RGBA: they do not encode
planes, drive GPIO, or claim to evaluate weighted display quality.

C example and Python demo CLI flags are `--output-mode equal-slot|weighted-bcm`,
`--pwm-bits N`, `--pwm-lsb-ns N`, and `--color-curve cie|gamma`.
For example, after verifying the Pi 5 wiring/topology, the native runtime demo
can use `build/release/example_runtime --gpio --output-mode weighted-bcm
--pwm-bits 11 --pwm-lsb-ns 130 --color-curve cie`. The legacy `./example` accepts
the same weighted settings with its existing drawing/media options.

The native runtime example defaults to **plane-major weighted BCM**:

```bash
taskset -c 0-2 ./build/release/example_runtime --width 192 --height 192 \
  --file shaders/cartoon.glsl --pwm-bits 11 --pwm-lsb-ns 130 --verbose
```

Select it explicitly with `--output-mode weighted-bcm-plane-major`, or switch
back to row-major with `--output-mode weighted-bcm` (also `bcm` in the native runtime).
Row-major scans all bitplanes for a row pair before advancing; plane-major
scans all row pairs at each bitplane before advancing. Pulse weights, shift
count, and full-cycle frame swaps are unchanged. Plane-major spreads light
pulses over the cycle to reduce visible seams and rolling-shutter banding.

For video comparison, the Python demo accepts `--video /path/to/clip.mp4
--seconds 30 --brightness 64 --preserve-aspect`, alongside either output mode.
This requires the FFmpeg-enabled in-place extension (`HUB75_BACKEND=gpu`), not
the default CPU-only build. See [video demo build and comparison commands](python/README.md#video-comparison-with-the-demo).

In C, initialize `h75_config c` with `h75_config_default(&c)`, then set
`c.output_mode = H75_OUTPUT_WEIGHTED_BCM` (or `H75_OUTPUT_WEIGHTED_BCM_PLANE_MAJOR`)
before creating/starting the runtime.
In Python, set `output_mode=h.OutputMode.WEIGHTED_BCM` (or
`h.OutputMode.WEIGHTED_BCM_PLANE_MAJOR`) and optionally
`pwm_bits=11, pwm_lsb_ns=130, color_curve=h.ColorCurve.CIE` on `DisplayConfig`;
keep `offscreen=True` until you intend to activate hardware.

Requested timing is best effort, not an electrical pulse-width guarantee.
Plane/cycle duration arithmetic uses 64-bit nanoseconds; output-buffer validation
uses the selected mode's plane count. Weighted tone mapping is deferred;
jitter and temporal quantization dithering are legacy-only. Optional fixed
spatial dithering (`dither` / `--dither N`, default 0) works in either mode.

The hardware-free encoder API is in `include/weighted_bcm.h`:
`h75_weighted_lut_build()`, `h75_weighted_word_count()`, and
`h75_weighted_encode()`, plus `h75_weighted_spatial_build()` and
`h75_weighted_encode_spatial()` for optional cached spatial noise. It accepts
already-preprocessed, tightly packed RGB or
RGBA (alpha ignored), with parallel port images stacked vertically and chained
panels laid out horizontally. Existing image/panel mapping can run before this
encoder; it does not invoke those callbacks or mutate their state itself.
The shared frame-delivery mapper invokes existing image/panel preprocessing
before the encoder, using scratch buffers only when needed. It caches weighted
LUTs per mapper thread and rebuilds them when curve, gamma, brightness or PWM
precision changes. Spatial offsets are cached separately by geometry and dither
strength; they do not depend on frame number or scan refresh. The legacy encoder
and its color-processing path are retained.
It emits only data-pin bits, in LSB-first plane × scanned-row × width order.
Buffers and LUTs are caller-owned; the encoder has no global mutable state.

CIE uses inverse perceptual L*: `L = byte/255 * 100`, then
`Y = L * 27/24389` for `L <= 8`, otherwise `Y = ((L+16)/116)^3`.
GAMMA uses `powf(byte/255, gamma)`. Both use float32 calculations, followed by
linear drive scaling by `brightness/254`, clamping, and rounding at final PWM
precision only. Thus brightness 0 is black and 254 is full drive. The three
logical channel LUTs are built directly at 1–11-bit precision; no corrected
8-bit intermediate, jitter mask or temporal quantization dithering is used.
Optional spatial noise perturbs dark source bytes before LUT lookup, matching
the original mapper's effect; it does not quantize the corrected curve to 8 bits.
Legacy processing is unchanged. Per-panel preprocessing, if used, remains
separate from this high-precision curve conversion.

The internal scanner API is in `include/weighted_rio.h`. It uses the same
encoder and scanner helpers in the runtime and legacy entry points. Scanner
selection is once at startup, not inside the pixel loop. Unsupported hardware
is rejected rather than falling back. Both weighted entry points use the same
GPIO advisory lock as the existing runtime; stop/error paths blank before
releasing frame ownership or unmapping registers.

Row-address policies are shared in `src/row_address.c`. Weighted output defaults
to direct row addressing (offset 0): it latches each row before exposing it.
Equal-slot retains its historical offset -1 and existing address arithmetic.
Both retain `ADDRESS_LSB_IS_A` wiring. An explicit build-time
`ROW_ADDRESS_Y_OFFSET` applies to both modes; `WEIGHTED_ROW_ADDRESS_Y_OFFSET`
overrides it for weighted output only. No address decisions occur per pixel.

### Weighted scanner memory and hot path

- Compact queue frames remain plane-major. On a **new held frame only**, the
  scanner copies into a private 64-byte-aligned staging buffer in scan order:
  `[row][plane][pixel]` in row-major mode or `[plane][row][pixel]` in plane-major mode.
- Each staged uint32 already contains data, row-address and OE blanking bits,
  plus a startup snapshot of non-HUB75 output bits. Repeats stream the same
  buffer without repacking. A typical 64×32×11 scan uses 88 KiB of staging,
  plus 128 bytes of prefetch padding. There is no expanded pair of clock words.
- Initialization allocates and touches staging pages; preparation writes all
  pixel words before the first scan. Row/plane descriptors and counter delays
  are precomputed once. The scan loop does no allocation or image/LUT access.
- The pixel kernel prefetches ahead, loads eight consecutive words, and emits
  two direct RIO Out stores per pixel (clock low/high). Only an OR for CLK is
  left per pixel. No mode/port/brightness/data branch, stop polling, timer read,
  callback, or division occurs inside the pixel burst. Loop control is once per
  eight pixels; widths must be divisible by 16. Device completion barriers are
  at control boundaries, not per pixel.
- Exposure uses the AArch64 virtual counter, with requested durations rounded
  up to counter ticks. OE stays blank during address changes and latching.
  The scanner can shift part of the next step during the current exposure,
  retaining the current address and finishing any remaining shift while blank.

Cache hints/first-touch are not a guarantee against Linux preemption, paging,
or capacity misses on large chains. No automatic `mlockall` or scheduler/host
tuning is introduced. Requested exposure is best effort; control/MMIO overhead
and preemption can lengthen it.

The output SPSC slot size is `pwm_bits × scanned_rows × width × 4` bytes in
weighted mode, not the legacy `bit_depth` slot count. Slots remain immutable
while held. Only at a complete-cycle boundary does the shared handoff adopt a
published successor; otherwise it repeats the held frame without restaging.
One `scanned` statistic is one complete cycle, including repeats. Cancelled
partial cycles do not increment it. Input submission/consumption, conversion,
and scan statistics remain distinct; `flush()` waits for input consumption,
not a guarantee that the physical panel has finished showing every submission.

Run pin-free tests with `make test-row-address test-weighted-bcm test-weighted-rio
test-weighted-delivery test-runtime` (all are also in `make test`). Scanner tests
use compile-time RAM register/counter substitutions, check data/control ordering,
duration arithmetic, cancellation, and a successor published mid-cycle. Address
policy tests cover 16/32 scanned rows, wraparound, both address-bit orders and
explicit offsets. RGB-to-GPIO row markers cover upper/lower halves and the
192-wide, three-chain/three-port topology. Delivery
tests exercise the shared mapper/preprocessing, backpressure and dynamic LUT
updates. Runtime tests use anonymous RAM instead of MMIO to exercise weighted
startup, repetition, replacement and unsupported models—not electrical pulse
widths. Production builds contain no per-store test hooks. No test activates GPIO.

**ABI break:** embedding runtime ABI is now **3** (`hub75-runtime-3`) because
`h75_config.gpio_cpu` was removed. Rebuild all native clients and Python extensions
against matching headers/library; the import-time ABI check rejects ABI 2. The
separate legacy `hub75gpu_t` function-table API remains **2.0**; its layout did not
change in this affinity update. Initialize C configuration with
`h75_config_default()` before changing fields. Existing output defaults, color
processing and fixed-eight-pixel overlap are unchanged.

All physical scanners (equal-slot and weighted, legacy C, embedding C and Python)
now require their scanning thread's effective affinity to be exactly **CPU3**.
There is no `gpio_cpu` option or `--gpio-cpu` flag; old settings are rejected.
Native startup sets and verifies affinity before configuring GPIO. Startup fails
if CPU3 is absent, offline, excluded by a cpuset/cgroup, or affinity fails; no
fallback CPU is used. Offscreen rendering, imports, validation and producers do
not request affinity.

Continue launching applications with `taskset -c 0-2` to keep producers on CPUs0–2;
the scanner alone explicitly selects CPU3. Taskset is not a cgroup cpuset
boundary. CPU3 isolation/full-dynticks/IRQ handling remain separate deployment
prerequisites: affinity neither disables IRQs nor guarantees zero interrupts.
This library does not configure isolation, IRQs, governors or RT budgets, and
mandatory pinning does not depend on `HUB75_LEGACY_RT`.

Legacy `hub75_display_run()` and direct `hub75_display_run_pi4()` save the caller's
original mask and restore it after scanner/output cleanup. NULL means normal
stop; non-NULL means failure. Affinity errors, including restoration failures,
reach **stdout**; `./example` waits for producer cleanup and exits nonzero. The
library does not terminate an embedding process on affinity failure.

Pin-free `make test` uses compile-time fake affinity operations, never real CPU3
pinning. For user-operated acceptance only, inspect
`/proc/<pid>/task/<tid>/status`: the scanner's `Cpus_allowed_list` must be `3`,
while taskset-launched workers retain `0-2`. A sampled processor (`psr`) is not
proof of affinity. See [the CPU3 plan](GPIO_CPU3_PLAN.md) for physical acceptance.

Python and embedded C runtime (implementation preview)
------------------------------------------------------
The typed `hub75gpu` package now provides display/frame contexts, native-owned
images and draw lists, 3D scenes, SDF text and autonomous native playback. CPU
installation is the default; GPU/EGL/FFmpeg support is explicitly opt-in. Rendering,
pacing, queues and GPIO remain in C, with no per-frame Python callback.

See [Python installation/API/migration](python/README.md) and the
[validation record and remaining release gates](python/VALIDATION.md).
`python -m hub75gpu` defaults to offscreen operation; GPIO requires explicit
activation and verified wiring. Import/construction do not activate pins or tune
the host. The additive C contract is `include/hub75_runtime.h`; build the native
runtime example with `make example-runtime`.

### Native runtime dashboard

Build with `make example-runtime`, then add `-v` / `--verbose` for a live dashboard:

```bash
# Safe offscreen preview; Ctrl+C stops it.
./build/release/example_runtime --offscreen --retained --verbose

# Physical output: only after verifying Pi 5 wiring and CPU affinity setup.
taskset -c 0-2 ./build/release/example_runtime --width 192 --height 192 \
  --file shaders/whisper.glsl --verbose
```

The native demo defaults to GPIO output, 60 FPS, CIE, plane-major weighted BCM, and unlimited duration
(`--seconds -1` or `--seconds forever`). Use `--seconds N` or `--frames N` to
limit a run. Omitted chains/ports are inferred from width/height and the final
panel dimensions (64x64 by default).

Use `--brightness N` to set physical output brightness: **0..254**, default **200**;
0 is off and 254 is maximum. For example, append `--brightness 32` to the shader
command above. The dashboard shows the selected value as `Brightness N/254`.
This is the mapper's brightness setting, not a percentage or a shader parameter;
offscreen RGBA output is unchanged. Invalid/missing arguments produce a message
on stderr and exit with status 2.

Use `--file PATH` for native shader or video playback (GPU build required).
The file extension selects the playback type, **case-insensitively**:

- Shaders: `.glsl`, `.frag`, `.fs`.
- Videos: `.mp4`, `.m4v`, `.mkv`, `.webm`, `.mov`, `.avi`, `.mpg`, `.mpeg`, `.ts`.

For example, `--file shaders/grafeq.glsl` plays a shader, while
`--file /path/to/clip.MP4 --loop` repeats a local video. Unknown or missing
extensions are rejected with a clear error and exit status 2 before runtime
startup. The native CLI no longer accepts `--shader` or `--video` (the separate
Python demo's options are unchanged).

Add `--shader-aa fxaa` to a shader command to smooth jagged edges with a
native-resolution GPU post-process. It runs before the text overlay and keeps
shader resolution and readback size unchanged. The default, `--shader-aa off`,
skips the extra pass. FXAA can soften intentional one-pixel details and does
not recover detail missed by the original shader render.

Use `--speed N` with `--file` to scale playback time independently of FPS.
The default is **1** (normal speed); **0.5** is half speed and **2** is double speed. The supported range is **0.001..100** (finite numbers only).
For shaders this scales both `iTime` and `iTimeDelta`; it does not change the
configured frame rate or GPIO refresh rate. For videos it scales presentation
timing (audio is not played). The dashboard shows the selected playback speed.

```bash
./build/release/example_runtime --gpio --width 192 --height 192 --fps 48 \
  --brightness 32 --speed 0.5 --file shaders/grafeq.glsl --verbose
```

The native CLI exposes both original dithering controls:

- `--quant-dither` / `-q`: temporal quantization dithering, **equal-slot only**
  (off by default).
- `--dither N` / `-l N`: fixed spatial hash dithering of dark pixels, in **both
  weighted-BCM and equal-slot modes**, with integer strength **0..10** (default
  **0**, disabled). Start with **1 or 2**.

For weighted BCM, add `--dither 2` to the shader command above; no output-mode
change is needed. Both options can be combined in equal-slot mode:

```bash
./build/release/example_runtime --gpio --width 192 --height 192 --fps 48 \
  --output-mode equal-slot --quant-dither --dither 2 \
  --brightness 32 --speed 0.5 --file shaders/grafeq.glsl --verbose
```

Weighted spatial dithering uses the same coordinate hash, per-channel offsets,
dark cutoff (source channel <80), strength scaling and clamping as the original
spatial algorithm. Offsets are generated once per geometry/strength change,
then reused for every source frame; they never change with time. The encoder
applies them during its existing RGB-to-bitplane pass. There is no extra image
pass, input mutation, temporal noise, or per-GPIO-refresh work. As in the original
effect, stronger settings can lift black pixels; brightness 0 still outputs black.

Temporal dithering (`-q`) still requires `--output-mode equal-slot`; weighted
mode rejects it explicitly. Offscreen mode does not encode BCM, so spatial
settings do not affect RGBA/dumps. The dashboard reports these settings and
whether they are applied. Both remain disabled by default.

For pin-free encoder performance checks, run `make bench-weighted-spatial`;
see [implementation and benchmark notes](tests/README-weighted-spatial.md).

The dashboard updates every **500 ms (2 Hz) on stderr**, leaving the final JSON statistics on
stdout unchanged. On an interactive terminal it uses a fixed-position alternate
screen, hides the cursor, and restores both on normal exit, errors, or Ctrl+C.
Rows are clipped to terminal dimensions to avoid wrapping. **Labels and values
have independent colors.** Labels retain the existing cyan/green/dim palette;
low-FPS/full-queue/high-latency labels turn yellow and new-drop labels turn red.
Values use one consistent **bright-blue** color, independent of whether they
rise or fall; there are no trend colors or animated color changes. CPU above 100%
is normal multicore usage, not itself a warning.

Set `NO_COLOR=1` to disable colors while retaining the fixed-position dashboard.
Redirected output and `TERM=dumb` receive plain-text snapshots without colors or
cursor controls.

Metrics are deltas over the displayed sample window, independent of benchmark
warmup resets:

- **Content FPS**: logical frames consumed per second, alongside configured target
  and submission rate. Direct draw/upload benchmarking is throughput-driven;
  target FPS is the playback pacing setting, not a measured rate.
- **Panel refresh Hz**: completed GPIO scan cycles per second, including repeats
  of a held frame; distinct from content FPS. Also shows mean scan-cycle time and
  mapper throughput. Offscreen mode reports refresh as unavailable.
- **CPU / RSS**: process-wide CPU across all threads (100% = one fully busy core,
  so multicore usage can exceed 100%) and current resident memory. CPU is a
  time-weighted rolling average of the last four updates (about two seconds at
  2 Hz); startup uses only available samples. This smooths tickless-core CPU-clock
  accounting bursts without clamping or changing the underlying counter. Other
  rates remain current-sample measurements. GPU utilization
  is not measured; CPU time is not a GPU load estimate.
- **Input queue / map drops**: current RGBA queue occupancy/capacity and interval
  plus lifetime mapping drops; this is not renderer-queue occupancy.
- **Latency**: interval mean and latest submit-to-logical-consumption time, not
  photon/display latency. Mean stage times show render/readback, acquisition wait,
  mapping and copying. These are coarse, overlapping wall-time measurements, not
  GPU timer queries or additive CPU costs; zero means no counted work in a sample.
- **Configuration / totals**: uptime, runtime state, source, topology, output mode,
  color curve, bit depth, and lifetime submitted/consumed/scan counters.

Dashboard averaging unit tests: `make test-runtime-dashboard`.
Offscreen CLI regression tests: `python3 tests/test_runtime_demo_cli.py`.
Include the optional shader time/speed test on an EGL-capable host with
`H75_TEST_GPU=1 python3 tests/test_runtime_demo_cli.py` (still no GPIO output).

This preview is not electrical/production qualification: local tests and measured
benchmarks are pin-free. Hardware timing and the proposed long-duration release
gates still need deployment validation.


shaders/cartoon.glsl
------------------
![Shader Demo 1](https://raw.githubusercontent.com/bitslip6/rpi-gpu-hub75-matrix/refs/heads/main/assets/shader_1.jpg)

shaders/cyber.glsl
--------------------
![Shader Demo 2](https://raw.githubusercontent.com/bitslip6/rpi-gpu-hub75-matrix/refs/heads/main/assets/shader_2.jpg)

shaders/voronoi.glsl (video)
--------------------
[![Shader Demo Video](https://img.youtube.com/vi/1Jd2xxN-WbU/0.jpg)](https://www.youtube.com/watch?v=1Jd2xxN-WbU)


Overview
--------
BitBang HUB75 data at steady 20Mhz. It supports a 9600Hz refresh rate on Pi5, and 1500Hz on Pi4, for a single 64x64 panel. Supports up to 3 ports with 2 pixels 
per port per clock cycle. The library handles the double buffering of frame data. Support for 24bpp RGB and 32bpp RGBA
source image data. Frame rates of >120Hz with 64 bits of BCM data are easily possible with chain lengths of 3 or more. 
Support for up to 64 bits of binary code modulation data (1/64 pwm cycle for 64 different color levels for each RGB value).

GPU support using Linux's Generic Buffer Manager (gbm), GLESv2, and EGL is also included. This means you can use 
OpenGL fragment shaders to render PWM data to the hub75 panel. Several shadertoy.org shaders are included in the shaders
directory.

Multiple tone mapping implementations are provided including ACES, reinhard, and exposure as well as saturation and 
contrast controls. Tone mapping compresses the upper and lower end of the linear sRGB data to provide a more natural
and balanced image on the LED panel. You can implement your own tone mapping by implementing the func_tone_mapper_t
function and setting it in the active hub75_display_t. Tone mapping changes take effect on the next frame update and 
do not add any delay after initial BCM mapping. 

Gamma correction is also provided. Global gamma can be controlled on the command line. Each red, green, and blue color
channel also has its own gamma correction to help improve color balance. In practice gamma of about 2.2 produces
generally good results. red, green, and blue gamma are multiplied against base gamma for each color channel. For 
factory color-balanced panels (very common), these should all be set to 1 as #define in include/rpihub75.h (default).

Linear color correction is also provided. You can linearly add + or - red, green and blue to the color channels 
by adjusting these values in the scene controls. This will affect the generated BCM data that is mapped on every frame.

No hardware clocks are required for operation so you can run the code with only group gpio
privileges. Operation is mostly flicker-free, however, you should see the improved response by running with nice -n -20
and running the real-time PREEMPT_RT patch on the kernel (6.6) as of this writing. PREEMPT_RT is mainline in 6.12
so hopefully no patches are required on the next raspbian release!

This implementation only supports rpi5 at the moment. It should be simple to add support for other PIs as only
the memory-mapped peripheral address for the GPIO pins is required. Preliminary GPIO peripheral offsets are in
rpihub75.h. There is a #ifdef PI3, PI4 and it defaults to PI5. If you are inclined, please test on an earlier PI
and send a PR with the correct offsets for ZERO, PI3, and PI4.

Please read HZeller's excellent write-up on wiring the PI to the HUB75 display.  I highly recommend using one of his
active 3 port boards to ensure proper level translation and to map the address lines, OE, and clock pins to all 3 boards



Persistent Pi 5 display-response setup
------------------------------------
For a quieter GPIO-emission CPU, stop display/GPIO/PIO applications, keep recovery
access, then inspect and install the reversible isolation profile:

```sh
sudo ./configure-system.py --dry-run
sudo ./configure-system.py
```

To undo changes owned by this installer:

```sh
sudo ./configure-system.py --restore
```

The installer backs up boot arguments, reserves CPU3, masks irqbalance, installs
root-owned helpers and enables automatic runtime isolation after boot. It never
drives GPIO, installs a kernel, changes the governor/RT budget or reboots. It
reports when an operator-controlled reboot is needed. See
[setup, persistence and recovery details](tests/README-configure-system.md),
including restoration of a system that was already manually configured.

Glossary
--------
### PWM 
modulates the pulse width of a signal (i.e., the "on" time vs "off" time) to control the average power delivered to a device, typically using fixed frequency and variable duty cycles. PWM is sometimes used in place of BCM in this document.

### BCM 
modulates the signal based on binary values. It uses a binary sequence, where each bit's on/off duration is proportional to its weight in the sequence. BCM is more efficient at low brightness levels than PWM, as it distributes "on" periods more evenly.

### Gamma
mapping linear color space to a compressed color space where colors in the lower band (say 0-64 for 8bit RGB)
are spread out so that the color values ramp exponentially. This more closely matches human eye perception but does
remove dynamic range at the low end of the spectrum producing image quantization in darker regions.

### Dithering 
When you apply gamma correction, you compress the dynamic range of your RGB values, especially for dark colors. The colors that should have been represented by a smooth gradient are reduced to just a few distinct levels. Dithering helps by distributing the error introduced by this quantization process over neighboring pixels.

###Tone Mapping
Tone mapping takes normalized RGB data (0-1) and maps each RGB channel to a different value accoring to the
mapping function. These functions are designed to compress the upper and lower regions of an image to preserve High Dynamic
Range in a lower dynamic range format. Several are provided and they are easy to implement. Experiment with what works for
your scene. Reference: https://www.cl.cam.ac.uk/teaching/2122/AGIP/07_HDR_and_tone_mapping_1pp.pdf

###GLSL 
(OpenGL Shading Languate) GLSL is a high-level shading language based on the C programming language, designed for programming shaders in OpenGL API. It allows custom vertex, fragment and compute shaders to control rendering pipeline of 3D graphics applications, enabling effects such as lighting, texture mapping, and other visual effects.

###SDF 
(Sine Distance Field): a function that defines a shape in 3d space. The function produces outputs such that points outside the object are positive values, the surface of the shape is at point 0 and points inside the shape are negative.

Build & Install - Raspbian Lite
-------------------------------
``` bash
# Raspbian Desktop will produce flicker on the display. Use raspbian lite or dietpi os for best response
# isolate cpu 3 from kernel irqs - we use cpu3 for realtime pin control
echo " isolcpus=3 nohz_full=3" | sudo tee -a /boot/firmware/cmdline.txt

echo "performance" | sudo tee /sys/devices/system/cpu/cpufreq/policy0/scaling_governor

sudo apt update
sudo apt upgrade
# build dependencies for rpi-gpu-hub75-matrix
sudo apt install build-essential gcc make libgles2-mesa-dev libgbm-dev libegl1-mesa-dev libavformat-dev libswscale-dev

# for compiling the video player support (optional) (currently in devlopment)
sudo apt install libavformat-dev libswscale-dev ffmpeg
# you must reboot after installing ffmepg libraries to use opengl.
# not sure why this is, but you should reboot after intalling the ffmpeg dependencies


git clone https://github.com/bitslip6/rpi-gpu-hub75-matrix
cd rpi-gpu-hub75-matrix

# NOTE: you cannot compile for multiple boards. pin configuration is defined at compile time
# compile with support for hzeller's 3 port board (default):
# https://www.electrodragon.com/product/rgb-matrix-panel-drive-board-raspberry-pi/
make DEF="-DHZELLER=1"
# OR compile with support for Adafruit single-port HUB75 HAT:
make DEF="-DADA_HAT=1"
# OR Adafruit triple-port HUB75 HAT:
make DEF="-DADA_3HAT=1"
# OR edit include/rpihub75.h and edit the #define for pin mapping if using a different board or pin configuration

# install the library in /usr/local
sudo make install

# compile the example program
gcc -Wall -O3 -mtune=native example.c -o example -lrpihub75_gpu
# or use the makefile
make example

# get command line help
./example
# render a shader to 1 64x64 panel, bit depth 32, 120 fps, gamma 1.6, 50% brightness
./example -x 64 -y 64 -d 32 -f 120 -g 1.6 -b 128 -s shaders/cartoon.glsl
# render a IQ's "happy jumping" shader to 128x128 panel, bit depth 64, 2 ports, 2 panels, 60 fps, 
# mirrored and flipped, 64bit color, 255 brightness (100%), gamma 2.4, saturation tone mapping level 1.8, quant dithering, spatial dithering level 2
./example -x 192 -y 192 -p 3 -c 3 -i mirror_flip -b 255 -g 2.4 -t saturation:1.8 -q -l 2 -s shaders/happy_jump.glsl
# render the triangle demo on the CPU, 3 ports with 3 panels each (192x192), see example.c for basic library usage.
./example -x 192 -y 192
# render movie 
./example -x 128 -y 128 -d 24 -f 60  -g 2.2 -s shaders/lines.glsl
``` 

Compile RealTime Kernel
-----------------------
``` bash
# for compiling the PREEMPT_RT kernel patch (optional)
sudo apt install git vim bc bison flex libssl-dev libncurses5-dev

# real-time kernel patch to remove any flicker:
# compile real-time patch for rpi5 6.6 kernel
# make sure these instructions are updated, visit https://raspberrypi.com/documentation/computers/linux_kernel.html#building

mkdir kernel
git clone --depth=1 --branch rpi-6.6.y https:/github.com/raspberrypi/linux
wget https://mirrors.edge.kernel.org/pub/linux/kernel/projects/rt/6.6/patch-6.6.58-rt45.patch.gz
cd linux
zcat ../patch-6.6.58-rt45.patch.gz | patch -p1 --dry-run # make sure patch applies correctly
zcat ../patch-6.6.58-rt45.patch.gz | patch -p1
KERNEL=kernel_2712                                       # use kernel_8 for rpi1-4
make bcm2712_defconfig                                   # use bcm2711_defconfig for rpi1-4 

make menuconfig                                          # General -> Preemption Model -> select Real Time option
vi .config                                               # custome CONFIG_LOCALVERSION (helps you identify your kernel when runing uname -a)
make -j4 Image.gz modules dtbs
# wait about 30-45 minutes
echo $KERNEL
sudo make -j4 modules_install
sudo cp /boot/firmware/$KERNEL.img /boot/firmware/$KERNEL-backup.img
sudo cp arch/arm64/boot/Image.gz /boot/firmware/$KERNEL.img
sudo cp arch/arm64/boot/dts/broadcom/*.dtb /boot/firmware/
sudo cp arch/arm64/boot/dts/overlays/*.dtb* /boot/firmware/overlays/
sudo cp arch/arm64/boot/dts/overlays/README /boot/firmware/overlays/
sudo reboot
```


Hub75 Operation
---------------
All documentation refers to 64x64 panels. Your Mileage May Vary.
Pins: r1,r2,g1,g2,b1,b2, this is the color data. Each LED is actually 3 LEDs (red, green, and blue). The LED can be
on or off. We will be pulsing them on/off very quickly to achieve the illusion of different color values. Color data
is sent 2 pixels at a time, beginning on column 0. r1,g1,b1 is the pixel in the upper 32 rows, r2,g2,b2 is the pixel
in the lower 32 rows.

A,B,C,D,E are the address lines. These 5 pins represent the row address. 2^5 = 32, so depending on which bitmask is
set on the address lines, the 2 corresponding LED rows will be addressed for shifting in data. Data is shifted in on
the falling edge of CLK. After setting the address line, we set the pixel value for column 0 along with the clock, and then
we pull the clock low. That is pixel 0. We now shift in the next pixel and so on 64 times. If we have multiple panels we
simply continue shifting in data (in 64-column chunks) for as many panels as we have.

To actually update the panel, we must bring OE (output enable) line high (to disable to display) and toggle the latch
pin. data for one row is now latched. We advance the address row lines, drop the enable pin low (turn the display on)
and begin the process again.


Library Operation:
-----------------
See the header files for function definitions.

The library bit bangs the data out to the HUB75 panel at a steady 20Mhz. This is significantly faster on my scope than
hzeller's implementation by up to 10x. The software forks a thread that pulls from the PWM data and continuously pulses 
the rgb pins and the clock line. After each row, the Output Enable pin is driven high and the data is latched and the next
row is advanced. After 32 rows (or 1/2 panel height) are written to all 3 ports, the BCM buffer is advanced and the 
update begins again for the next "bit plane".

Since we are clocking in 2 rows of RGB data per clock cycle (R1, R2, G1, G2, B1, B2) at 20Mhz it takes 2048 clock cycles
to shift in data for 1 64x64 panel. This translates to a single 64x64 panel refresh rate of 9700Hz and allows us to chain
4 panels together per port at >2400Hz. 

Rather than call "SetPixel", you draw directly to a 24bpp or 32bpp buffer and then call this library's function
hub75_display_map_image_to_bcm() to translate the 24bpp/32bpp buffer to the BCM signal. The buffer that this function writes
the BCM data to is read from another thread by hub75_display_run().

hub75_display_run() will run until scene->do_render is set to false.

Minimum Program
---------------
```c
#include <pthread.h>
#include <rpihub75/hub75gpu.h>
#include <rpihub75/pixels.h>

static void* render_loop(void *arg) {
    hub75_display_t *scene = (hub75_display_t*)arg;
    for (;;) {
        RGB color = {255, 128, 64};
        hub_pixel(scene, 32, 16, color);          // draw into scene->image
        hub_line(scene, 5, 5, 32, 32, color);
        hub_line_aa(scene, 5, 5, 32, 32, color);  // anti-aliased

        // Map scene->image (or pass an external RGB/RGBA buffer) into BCM bitplanes
        hub75_display_map_image_to_bcm(scene, NULL);
        calculate_fps(scene->fps, scene->show_fps);
    }
}

int main(int argc, char **argv) {
    // Parse CLI into a display config
    hub75_display_t *scene = hub75_display_parse_args(argc, argv);
    // Validate and allocate internal buffers
    hub75_display_start(scene);

    // Start your render thread
    pthread_create(&scene->render_thread, NULL, render_loop, scene);

    // Drive the HUB75 output forever (until scene->do_render becomes false)
    hub75_display_run(scene);
}
```


Example using your own drawing buffer:
-------------------------------------
```c
hub75_display_t *scene = hub75_display_parse_args(argc, argv);
// example: scene->stride is 3 for 24bpp (RGB) or 4 for 32bpp (RGBA)
uint8_t *imageRGB = (uint8_t*)malloc((size_t)scene->width * scene->height * scene->stride);

int x = 32, y = 16;
uint8_t red = 255, green = 128, blue = 64;

// write one RGB pixel at (x,y)
size_t off = ((size_t)y * scene->width + (size_t)x) * scene->stride;
imageRGB[off + 0] = red;
imageRGB[off + 1] = green;
imageRGB[off + 2] = blue;

// Pass your buffer to be mapped (NULL would map scene->image)
hub75_display_map_image_to_bcm(scene, imageRGB);

calculate_fps(scene->fps, scene->show_fps);
```


Users can update either 24bpp RGB or 32bpp RGBA frame buffers directly and then call hub75_display_map_image_to_bcm() after rendering a new frame. Calling this method will translate the RGB data to BCM bit data. BCM data is organized as a multi dimensional
array of uint32_t data. Each uint32_t stores a bitmask for the r1,r2,g1,g2,b1,b2 pins for the current pixel's bit-plane. There
is no need to call any other functions as the hub75_display_run() code pulls directly from this buffer.


RGB to BCM Mapping
------------------

Data is indexed as follows where bcm is the current bit plane index (0 - bit_depth):

int offset = ((y * scene->width + (x)) * scene->bit_depth) + bcm;

using a linear mapping for RGB (255, 128, 0), the bcm data for a single pixel would map to:
r: 1,1,1,1,1,1,1,1,1,1,1...
g: 1,0,1,0,1,0,1,0,1,0,1...
b: 0,0,0,0,0,0,0,0,0,0,0...

these values would be precomputed after every frame and toggled for each display update (9600-2400Hz)


each bit plane (that is a uint32_t with all of the pin toggles for all 3 output ports for a particular pixel on a single 
bit plane, there are bit_depth number of bit planes per image) is updated atomically in a single write. This means there
is no need for double buffering to achieve a flicker-free display. Simply call hub75_display_map_image_to_bcm with your new image
buffer as often as you like. The data will be overwritten and the new PWM data will be updated immediately. This allows you
to draw to the display at up to 9600Hz (depending on the number of chained displays) however frame rates of about 120fps seem 
to produce excellent results and higher frame rates have diminishing returns after that.

Because we have a 9600-2400Hz refresh rate we can use up to 64bit PWM cycles. That means that each RGB value
can have 64 levels of brightness or 64*64*64 = 262144 colors. In practice though, values at the lower end (more bits off
than on) have a much more perceptible effect on brightness than values at the higher end (more on than off). This is because
the human eye is much more sensitive to brightness changes at darker levels than at brighter levels. To correct this I have
added gamma correction. See color calibration further in this document for details.


brightness is controlled via a 9K "jitter mask". 9K of random bytes are generated and if each random value is > brightness
level (uint8_t) the OE pin is toggled for the mask. when OE is toggled high, the display is toggled off. By applying this 
mask for every pixel, we are able to output our normal BCM color data and toggle the brightness value on or off randomly
averaging out to the current brightness level. This provides fine-tuned brightness control (255 levels) while
maintaining excellent color balance.

Alternatively, you can encode brightness data directly into the PWM data, however, this yields  poor results for low
brightness levels even when using 64 bits of BCM data. This feature is primarly for Pi3 & 4 models.


The mapping from 24bpp (or 32bpp) RGB data to BCM data is very optimized. It uses 128-bit SIMD vectors for the innermost
loop. All 3 output ports are mapped in a single line of code outputing a single byte containing 6 bits to output (2 outputs
per port (*upper and lower display halfs*) * 3 output ports)

```c
for (int j=0; j<bit_depth; j++) {
        // mask off just this bit plane's data
        uint64_t mask = 1L << j;
        bcm_signal[bcm_offset++] =
            (BIT1(r0,  k) << ADDRESS_P0_R1) | (BIT1(g0,  k) << ADDRESS_P0_G1) | (BIT1(b0,  k) << ADDRESS_P0_B1) |
            (BIT1(r0b, k) << ADDRESS_P0_R2) | (BIT1(g0b, k) << ADDRESS_P0_G2) | (BIT1(b0b, k) << ADDRESS_P0_B2) |

            (BIT1(r1t, k) << ADDRESS_P1_R1) | (BIT1(g1t, k) << ADDRESS_P1_G1) | (BIT1(b1t, k) << ADDRESS_P1_B1) |
            (BIT1(r1b, k) << ADDRESS_P1_R2) | (BIT1(g1b, k) << ADDRESS_P1_G2) | (BIT1(b1b, k) << ADDRESS_P1_B2) |

            (BIT1(r2t, k) << ADDRESS_P2_R1) | (BIT1(g2t, k) << ADDRESS_P2_G1) | (BIT1(b2t, k) << ADDRESS_P2_B1) |
            (BIT1(r2b, k) << ADDRESS_P2_R2) | (BIT1(g2b, k) << ADDRESS_P2_G2) | (BIT1(b2b, k) << ADDRESS_P2_B2);

    }
```


GPU Support
-----------
To add GPU shader support you will need to install glesv2, gbm and mesagl.
sudo apt-get install libgles2-mesa-dev libgbm-dev libegl1-mesa-dev

Support for single-buffer Shadertoy-style fragment shaders is included: pass your shader via -s on the command line.
This sets scene->shader_file. render_shader() in gpu.c will load the shader file and attempt to compile it. It will update
glUniforms iTime and iResolution like shadertoy, however no support for additional buffers or textures has
been added as of yet. Send a PR if you are inclined.

After rendering the shader, the frame buffer is read using glReadPixels() and pwm_mapped the same as the
CPU renderer. the render_shader loop does not return. It will attempt to usleep until scene->fps is matched.
If the GPU can not keep up with the current fps, no sleep is performed.



Compiling and Installing
------------------------
to build and install library and header files to /usr/local run:


```bash
# make sure to add " isolcpus=3 nohz_full=3" to /boot/firmware/cmdline.txt. If you run your program as root
# The library will attempt to set real-time scheduling priority on CPU 3, which will cause your
# kernel IRQs on CPU3 not to fire - making all other programs stop responding, including sshd.

# compile version without GPU support
make lib
# compile version with GPU support
make libgpu
# compile both versions
make 
# install headers and libraries in /usr/local
sudo make install
# you may need to manually run "sudo ldconfig" depending on your OS environment

# to compile a simple app (headers are installed to /usr/local/include/rpihub75)
gcc -O3 -Wall example.c -o example -lrpihub75_gpu

# print command line configuration help
./example 

# run glsl shader app for 1 64x64 panel on port0, 120fps, 48 bits bcm depth, gamma 2.2, 50% brightness
./example -p 1 -c 1 -x 64 -y 64 -d 48 -g 2.2 -f 120 -b 128 -s shaders/cartoon.glsl

```

Example Program
---------------

```c
#include <rpihub75/hub75gpu.h>
#include <rpihub75/pixels.h>

static unsigned ri(unsigned max) { return (max == 0) ? 0u : (unsigned)rand() % max; }

static void* render_cpu(void *arg) {
    hub75_display_t *scene = (hub75_display_t*)arg;
    const size_t buffer_sz = (size_t)scene->width * scene->height * scene->stride;
    uint8_t *image = (uint8_t*)calloc(1, buffer_sz);

    for (;;) {
        // Fade existing pixels
        for (size_t i=0; i<buffer_sz; ++i) image[i] = (uint8_t)(image[i] * 0.96f);

        uint16_t x1 = (uint16_t)ri(scene->width);
        uint16_t x2 = (uint16_t)ri(scene->width);
        uint16_t x3 = (uint16_t)ri(scene->width);
        uint16_t y1 = (uint16_t)ri(scene->height);
        uint16_t y2 = (uint16_t)ri(scene->height);
        uint16_t y3 = (uint16_t)ri(scene->height);

        RGB color = {(uint8_t)ri(250), (uint8_t)ri(250), (uint8_t)ri(250)};

        // Draw into scene->image via helpers (see pixels.h)
        hub_line(scene, x1, y1, x2, y2, color);
        hub_line_aa(scene, x2, y2, x3, y3, color);

        // Map to bitplanes
        hub75_display_map_image_to_bcm(scene, NULL);
        calculate_fps(scene->fps, scene->show_fps);
    }
}

int main(int argc, char **argv) {
    hub75_display_t *scene = hub75_display_parse_args(argc, argv);
    hub75_display_start(scene);

    if (scene->shader_file == NULL) {
        pthread_create(&scene->render_thread, NULL, render_cpu, scene);
    } else {
        // If -s points to a .glsl, shader will be used; if it points to a video, video renderer is used
        pthread_create(&scene->render_thread, NULL, render_shader, scene);
    }

    hub75_display_run(scene); // does not return
}
```


Command Line Arguments
----------------------
You can configure your setup for your application from the command line if you so choose by adding the call: 
```c
    hub75_display_t *scene = hub75_display_parse_args(argc, argv);
```

This will parse the following command line parameters and set up your hub75_display_t configuration for you.
If you prefer you can also hard code this configuration or load it from a configuration file. This structure
is required to call hub75_display_run(), and hub75_display_map_image_to_bcm() renders the linear RGB/RGBA data to the BCM buffers for rendering.


```txt
 Usage: ./example
     -s <file>         GPU fragment shader or video file (mp2, mp4, etc) to render
     -A                Preserve video aspect ratio with centered black bars
     -x <width>        image width              (16-384)
     -y <height>       image height             (16-384)
     -w <width>        panel width              (16/32/64)
     -h <height>       panel height             (16/32/64)
     -f <fps>          frames per second        (1-255)
     -p <num ports>    number of ports          (1-3)
     -c <num chains>   number of chains         (1-16)
     -g <gamma>        gamma correction         (1.0-2.8)
     -d <bit depth>    bit depth                (4-64) multiple of 4
     -b <brightness>   overall brightness level (0-254)
     -m <frames>       motion blur frames       (0-32)
     -l <dither>       dither strength, 0 = off (0.0-10.0)
    -i <mapper>       image mapper (u, mirror, flip, mirror_flip)
      // both sigmoid and saturation tone mappers accept a level ie: saturation:2.0
     -t <tone_mapper>  (aces, reinhard, none, saturation:0.5-5.0, sigmoid:0.5-2.0, hable)
     -j                adjust brightness in BCM data, only for pi3-4
     -z                run LED calibration script
     -o                display FPS counters and panel refresh rate in Hz
```



Odds and Ends
-------------
* quantization dithering has been added

I am currently investigating chaining multiple rp2040 chips to multiple chains of HUB75 panels to improve the image 
stability and the number of supported chained panels. Current thinking is rpi5 has 2 spi lines which are capable of 50Mhz
operation. Split between 4 rp2040s that allows for 25Mhz data update to each rp2040. With 8 panels attached to each rp2040
we could address 32 panels with 100Mhz total bandwidth. If we downsample frame data to a 256 color palette, we can send
data to 1 pixel as a single byte. This would allow us to send a single frame of 8 panels in 32KB. at 60fps we have 1.9MB/s
per rp2040. This data can be sent at 16Mhz. This could allow us to send SPI data to up to 6 rp2040 chips at 16Mhz each
and 60fps with 8 panels on each rp2040.

The frame data would have a 256-entry 32bcm palette for a total of 1024 bytes at the beginning on the frame describing
the 256 colors in the frame's palette. each pixel could then be sent as a single byte as a lookup to the palette color.
This would allow us to send data 3x faster to the rp2040 chips.

Once frame data was loaded on the rp2040 chip. pio would use a lookup table from raw frame bytes to bcm data and shift out
to the 6 color registers on the current BCM cycle. This data format would allow us to store a huge amount of image data in
the rp2040 256KB sRAM which still maintains good color response and excellent refresh rates. This method would also allow
us to shift in data faster than the pi5 20Mhz upper limit on GPIO and clock data in at the limit of the HUB75 panels (32-40Mhz)

So far I have only been working on the math to see if this makes any sense. Since it seems possible I might make a rp2040 
implementation and see if 50Mhz bandwidth is achievable over grounded cat5e. After that, programming the PIO to perform the
BCM palette lookup and shit out the data at 20Mhz+ will be the final test to see if this is a viable method of controlling
additional panels at a high refresh rate.

Compiler Flags
--------------
* be sure to add -O3 to gcc when compiling your source.
* -ffast-math reduces some precision but improves performance for some cases.
* -mtune=native will compile for your CPU optimizations.
* -Wdouble-promotion can help identify a lot of places where you are actually using double precision (64 bit) not single precision (float)
   obviously, 64bit floats are at least 2x slower than single precision.
* -fopt-info-vec will show you loops the compiler was able to vectorize for you (SIMD, AVX, SSE, ETC)



investigation:
blue noise dithering


From a new raspibian lite system. install rpi-gpu-hub75-matrix and Linux realtime kernel for
silky smooth hub75 panels

