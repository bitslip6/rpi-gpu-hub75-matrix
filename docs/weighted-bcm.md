# Weighted BCM, Scanner Internals & Dashboard Metrics

This document covers the internal pixel pipeline, Pi 5 RIO weighted BCM scanner,
CPU3 affinity model, and live dashboard metrics. For installation and usage, see
the [root README](../readme.md).

## Weighted BCM output

The C runtime (`include/hub75_runtime.h`, ABI 8) and Python bindings support
three output modes:

| C / Python enum | CLI `--output-mode` | Description |
| --- | --- | --- |
| `H75_OUTPUT_WEIGHTED_BCM_PLANE_MAJOR` / `OutputMode.WEIGHTED_BCM_PLANE_MAJOR` | `plane-major` (CLI default) | Weighted BCM scanning all row pairs per bitplane before advancing. Spreads light pulses over the cycle to reduce seams and rolling-shutter banding. |
| `H75_OUTPUT_WEIGHTED_BCM` / `OutputMode.WEIGHTED_BCM` | `row-major` | Weighted BCM scanning all bitplanes for a row pair before advancing. |
| `H75_OUTPUT_EQUAL_SLOT` / `OutputMode.EQUAL_SLOT` | `equal-slot` (C `h75_config_default` default) | Legacy fixed-slot BCM using `bit_depth` (32–64 slots) and optional temporal quantization dithering. |

Key weighted-mode fields on `h75_config` / `DisplayConfig`:

| Field | Default | Range / Values |
| --- | --- | --- |
| `pwm_bits` | `11` | `1..11` |
| `pwm_lsb_ns` | `130` | positive `uint32` nanoseconds |
| `color_curve` | `CIE` | `CIE` (inverse CIE L\*) or `GAMMA` (power-law using `gamma`) |
| `dither` | `0` | integer `0..10` fixed spatial noise (works in all modes; GPIO only) |
| `video_record` | `false` | CLI `--camera-mode`: split/interleave MSB planes for flicker-free camera recording |
| `auto_trim_dark` | `false` | CLI `--auto-trim-dark`: duty-compensated trimming of guaranteed-zero upper bitplanes at low brightness |
| `pio_oe` | `false` | CLI `--pio-oe`: Pi 5 RP1 PIO DMA hardware-timed `PIN_OE` pulses via `/dev/pio0` |
| `frame_pause_us` | `0` | `0..50000` us blanked OE-high pause after each weighted cycle |
| `rt_sched` | `true` | best-effort `SCHED_FIFO` + `mlockall()` on weighted GPIO scanner (disable with `--no-rt`) |

Physical weighted output supports Pi 5 RIO only; starting it on other hardware
returns `H75_UNSUPPORTED` (`UnsupportedError`) rather than falling back. Physical
weighted queues require a power-of-two `queue_depth >= 2` so the held frame stays
reserved while a successor is published. Offscreen displays accept all modes on
any host, consuming/reading back RGBA without encoding or driving GPIO.

### Color curves & spatial dithering

- **CIE**: inverse perceptual L\* (`L = byte/255 * 100`; `Y = L * 27/24389` for
  `L <= 8`, else `Y = ((L + 16)/116)^3`).
- **GAMMA**: `powf(byte/255, gamma)`.

Both compute in float32, scale linearly by `brightness / 254`, clamp, and round
directly at final 1–11-bit PWM precision (no 8-bit intermediate). Thus brightness
`0` is black and `254` is full drive.

Optional spatial dithering (`-d N` / `--dither N`, `0..10`) perturbs dark source
channels (`< 80`) before LUT lookup using a coordinate hash cached once per
geometry and strength. It adds no extra image pass or temporal noise. Temporal
quantization dithering (`--temporal-dither`) is legacy `equal-slot` only.

### Encoder & scanner hot path

- Hardware-free encoder API: `include/weighted_bcm.h` (`h75_weighted_lut_build`,
  `h75_weighted_word_count`, `h75_weighted_encode`,
  `h75_weighted_spatial_build`, `h75_weighted_encode_spatial`). Buffers and LUTs
  are caller-owned with no global mutable state.
- Internal scanner API: `include/weighted_rio.h`. Uses the shared GPIO advisory
  lock; stop/error paths blank output before releasing frame ownership or
  unmapping registers.
- Row-address policies (`src/row_address.c`): weighted output defaults to direct
  row addressing (offset `0`, latching each row before exposing it); `equal-slot`
  retains historical offset `-1`. Build-time `ROW_ADDRESS_Y_OFFSET` /
  `WEIGHTED_ROW_ADDRESS_Y_OFFSET` override these defaults.
- **Staging & burst emission**: compact queue frames stay plane-major
  (`pwm_bits * scanned_rows * width * 4` bytes). Only when a new held frame is
  adopted at a complete-cycle boundary does the scanner stage into a 64-byte-aligned
  private buffer in scan order (`[row][plane][pixel]` or `[plane][row][pixel]`)
  with data, row-address, OE-blank, and preserved non-HUB75 bits pre-baked.
  Repeats stream the same staged buffer with no repacking or allocation.
- The pixel burst prefetches ahead, loads 8 consecutive words, and emits two
  direct RIO Out stores per pixel (clock low/high); widths must be divisible by
  16. Exposure uses the AArch64 virtual counter (or RP1 PIO DMA when `--pio-oe`
  is enabled).

## Mandatory CPU3 scanner affinity

All physical scanners require their scanning thread's effective affinity to be
**exactly CPU 3**. Native startup sets and verifies affinity before configuring
GPIO and fails cleanly if CPU 3 is absent, offline, or excluded by a cpuset.

Launch physical GPIO programs with `taskset -c 0-2` so render/mapper/decoder
threads stay off CPU 3, and persist CPU 3 isolation with
`sudo ./configure-system.py` (see [tests/README-configure-system.md](../tests/README-configure-system.md)).
Offscreen rendering, imports, and validation never request CPU affinity.

For deeper design history, see the documents in [docs/design/](design/).

## Live dashboard metrics (`-v` / `--verbose`)

The live dashboard updates every **500 ms (2 Hz)** on `stderr`, leaving final
JSON/stats output on `stdout` untouched. On interactive terminals it uses the
alternate screen buffer and restores cursor/screen state on exit or `Ctrl+C`.
Set `NO_COLOR=1` to disable ANSI colors while keeping live updates; redirected
output and `TERM=dumb` receive plain-text snapshots.

- **Content FPS**: logical frames consumed per second alongside target FPS and
  submission rate.
- **Panel refresh Hz**: completed physical GPIO scan cycles per second (including
  repeats of a held frame), mean scan-cycle time, and mapper throughput.
- **CPU / RSS**: process-wide CPU across all threads (`100%` = 1 full core;
  4-sample / ~2 s rolling average) and resident memory.
- **Input queue / map drops**: current RGBA ring occupancy and interval/total
  mapping drops.
- **Latency & stage times**: submit-to-consume latency and coarse overlapping
  per-stage wall times (`render`, `wait`, `map`, `copy`).
- **Scanner status**: active `SCHED_FIFO`, `mlockall`, OE timing (`RIO-SW` vs
  `PIO-DMA`), camera mode, dark-trim active bits, and blank pause.

## Glossary

- **PWM / BCM**: Pulse Width Modulation controls brightness by on/off duty cycle.
  Binary Code Modulation groups exposure into binary-weighted bitplanes
  (`1, 2, 4, ..., 2^(N-1)`), achieving high bit depth with fewer latch/shift steps.
- **CIE L\* / Gamma**: Perceptual lightness curves that allocate more precision
  to dark tones where human vision is most sensitive.
- **Dithering**: Perturbing dark pixel values before quantization to trade tiny
  spatial noise for smoother dark gradients.
- **Tone Mapping**: Compressing HDR values (`0..1+`) into displayable RGB using
  ACES, Reinhard, Hable, saturation, or sigmoid curves (`equal-slot` mode).
- **GLSL**: OpenGL Shading Language used for Shadertoy-compatible fragment
  shaders rendered via EGL/GLES/GBM on the Raspberry Pi GPU.
- **SDF**: Signed Distance Field — precomputed glyph distance textures rendered
  crisply at arbitrary sizes, weights, and outlines without per-frame font rasterizing.
