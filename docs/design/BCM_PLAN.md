# Weighted BCM implementation plan

## Goal

Add an optional 11-bit, binary-weighted BCM output alongside the existing
32–64 equal-duration-slot output. Keep shaders, video, drawing, panel mapping,
and the existing output behavior intact. Implement basic unit tests, then
judge color quality on the display. No scope/pulse-timing test project.

Current lifecycle follow-up: physical equal-slot/weighted scanners now require
native CPU3 affinity, with runtime ABI 3 and no CPU-selection setting. See
`GPIO_CPU3_PLAN.md`; this does not change weighted timing/color/row ownership.

## Initial scope

- Pi 5 RIO output; retain support for 1–3 parallel ports and chained panels.
- Default to the existing output mode so current applications keep working.
- New mode defaults to 11 PWM bits and a 130 ns requested LSB exposure.
- CIE correction for the new mode, with an optional existing gamma curve.
- No PIO backend, temporal dithering, or Pi 3/4 weighted scanner initially.
- Reject weighted output on unsupported hardware rather than silently falling back.

## 1. Add explicit output configuration

- Add an output-mode enum: existing equal-slot output or weighted BCM.
- Add separate `pwm_bits`, `pwm_lsb_ns`, and color-curve settings. Do not change
  the meaning of the existing `bit_depth` setting.
- Initially support 1–11 PWM bits; validate timing and buffer-size calculations.
- Expose the settings through the C runtime, Python configuration/bindings,
  and example CLI. Keep defaults unchanged for existing output.
- Update the runtime ABI/version and Python bindings together if the public
  configuration structure changes; document that native clients must rebuild.

Main files: `include/hub75_runtime.h`, `include/hub75gpu.h`, `src/runtime.c`,
`src/util.c`, and `python/hub75gpu/`.

## 2. Implement a separate weighted-plane encoder

Add a small module such as `src/weighted_bcm.c` and `include/weighted_bcm.h`.

- Build per-channel lookup tables mapping input bytes directly to PWM values
  in `0..(2^pwm_bits - 1)` using float32 calculations.
- Apply the selected color curve/tone mapping without an intermediate
  gamma-corrected 8-bit byte. Clamp and round only at final PWM precision.
- Define weighted-mode brightness as linear drive scaling after color mapping,
  retaining the public 0–254 brightness range. Keep legacy brightness unchanged.
- Pack each binary plane into GPIO words using existing pin/channel ordering
  and parallel-port layout.
- Retain compact plane-major storage: `planes × scanned_rows × width` words.
- Reuse image/panel preprocessing where practical, but leave the current
  equal-slot encoder unchanged. Do not use its jitter mask or quantization
  dithering in weighted mode; document these as legacy-only settings initially.

## 3. Add a weighted RIO scanner

- Add a scanner selected once at startup, outside the pixel hot loop.
- For each row address, emit all PWM planes with exposure proportional to
  `pwm_lsb_ns × (1 << plane)`.
- Blank OE during row-address changes and latching.
- Start with straightforward blank → shift → latch → expose sequencing.
- Use a dedicated short-delay/busy-wait helper, not ordinary OS sleeps, for
  exposure timing. Requested durations are best-effort until display evaluation.
- Preserve blanking on stop/error and the existing GPIO ownership lock.
- Implemented: overlap next-plane shifting with the previous exposure in
  fixed eight-pixel bursts, with counter/stop checks between bursts and an
  adaptive admission margin. Short/expired exposures finish before remaining blank
  shifting; wait only to the original deadline, then latch while blank.
  Final exposure drains before cycle return. See `tests/README-weighted-overlap.md`
  for timing caveats and the hardware-free validation scope.

Main integration points: `src/runtime.c` and `src/rpihub75.c`. Share the new
encoder/scanner helpers between runtime and legacy/example entry points rather
than maintaining two weighted implementations.

## 4. Wire frame delivery and builds

- Allocate output buffers using the selected mode's plane count.
- Reuse the existing SPSC handoff and held-frame ownership; do not redesign
  the queue as part of this change.
- Switch frames only at complete weighted-cycle boundaries. Repeat the held
  frame when no replacement is available.
- Keep existing frame statistics meaningful: one scan is one complete cycle,
  not one plane sweep.
- Include the new module in CPU/GPU library builds and Python packaging.

## 5. Add basic unit tests

Hardware-free tests should cover:

- LUT black/full-scale endpoints, monotonicity, brightness, and known CIE values.
- Preservation of distinct low-input values at 11-bit precision.
- Plane encoding and reconstruction of PWM values, including individual bits.
- RGB ordering, upper/lower rows, parallel ports, and chained-panel offsets.
- Plane-duration calculations and configuration/buffer-size validation.
- Complete-cycle frame replacement/repetition using a mock scanner boundary.
- Existing output defaults and existing C/Python tests still passing.

Do not add electrical pulse-width assertions or a timing measurement harness.

## 6. Evaluate on the display

- Add a small example with dark grayscale ramps, RGB ramps, and dim mixed colors.
- Run the same content with existing output and weighted BCM.
- Check dark detail, hue, brightness, flicker, ghosting, and usable refresh rate.
- Adjust requested LSB duration and overlap behavior based on visible results.
- Document how to enable the mode and any observed limitations.

## Completion criteria

Both output modes build and are selectable from C/Python/examples; existing
behavior remains the default; basic unit tests pass; and weighted BCM can be
run on the Pi 5 display for visual comparison. Further timing instrumentation,
PIO support, and dithering are follow-up work, not prerequisites.
