# Implementation Plan: Option #2 — Auto-Trimming Dead Top Planes, RT-Pause Validation & PIO Feeder Hardening

## 1. Goals & Motivation

Even with Phase 1 (`SCHED_FIFO` + `mlockall` + lock-free `rio_scan_pool`), Phase 2 (`--pio-oe` RP1 PIO DMA hardware-timed `PIN_OE`), and `--video-record` (sub-frame MSB plane splitting), three remaining hardware/system inefficiencies can still limit refresh rate or cause subtle periodic flicker:

1. **Guaranteed-zero upper bitplanes at low `--brightness`:**
   - In `h75_weighted_lut_build()` (`src/weighted_bcm.c`), linear brightness scaling (`mapped * (brightness / 254.0f) * ((1 << pwm_bits) - 1)`) caps the maximum LUT value below `1 << (pwm_bits - 1)` whenever `brightness < 127`.
   - For example, with `--pwm-bits 11 --pwm-lsb-ns 130 --brightness 64`:
     - Maximum LUT value = `round(2047 × 64 / 254) = 516` (`0b010_0000_0100`).
     - **Plane 10 (`4.26 ms` / 32 rows) is 100% zero for every pixel**, and Plane 9 (`2.13 ms`) is only non-zero for input `255`.
     - Scanning guaranteed-zero upper planes wastes **38%–58% of every frame** as dark time, holding base refresh at ~90 Hz instead of ~150–240 Hz and creating wide dark intervals between light pulses on camera recordings.
2. **Silent under-provisioning of `--frame-pause-us` vs. kernel RT throttling:**
   - `src/gpio_rt.c` currently warns only when `frame_pause_us == 0`.
   - On a host with `sched_rt_runtime_us = 990000` / `sched_rt_period_us = 1000000` (1.0% non-RT budget = `10,000 µs/s`), `--frame-pause-us 80` at ~90 Hz provides only `7,200 µs/s`, so the Linux RT throttler still stalls CPU3 for ~10 ms once every second.
3. **PIO DMA feeder contention during heavy `.mp4` decoding / shader load:**
   - `pio_oe_feeder_main()` (`src/pio_oe.c`) currently runs on CPUs 0–2 at default `SCHED_OTHER` priority with `buf_count = 3` (~33 ms queue headroom). Under heavy FFmpeg decode bursts on CPUs 0–2, elevating feeder priority and increasing `buf_count` to `4` eliminates any risk of TX FIFO underrun.

---

## 2. Physics & Brightness-Preservation Analysis for Auto-Trimming Dead Top Planes

Visual LED brightness is proportional to **average duty cycle**, not raw on-time per cycle:

$$\text{duty} = \frac{t_{\text{on}}}{T_{\text{cycle}}}$$

Dropping guaranteed-zero upper planes shortens $T_{\text{cycle}}$, which **increases** average duty cycle (making the display brighter) unless compensated. For example, at `--pwm-bits 11 --pwm-lsb-ns 130 --brightness 64`:

| Strategy | Active Planes | Max LUT | Exposure Time | Est. Cycle Time (192 px, ~21.5 µs shift) | Base Refresh | Peak Row Duty | Relative Brightness |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (no trim) | 11 (`0..10`) | 516 | 8.52 ms | ~12.35 ms | ~81 Hz | 0.543% | 1.00× |
| Naive trim (no duty compensation) | 10 (`0..9`) | 516 | 4.26 ms | ~8.1 ms | ~123 Hz | 0.828% | **1.52× brighter** |
| **Duty-compensated trim** | **8 (`0..7`)** | **~220** | **1.06 ms** | **~5.5 ms** | **~182 Hz** | **0.543%** | **1.00× (matched)** |

### Recommended Design: Duty-Compensated Auto-Trim (`--auto-trim-dark`)

Make auto-trimming an explicit, opt-in weighted-mode boolean (`bool auto_trim_dark`, CLI `--auto-trim-dark`, default `false` so existing tests and calibrated brightness curves remain 100% unchanged unless requested):

1. **Compute target nominal duty cycle** from the requested `(pwm_bits, pwm_lsb_ns, brightness, rows, width)`:
   - Estimate per-row shift duration using the measured Pi 5 PCIe→RP1 RIO shift rate ($t_{\text{shift}} \approx \text{width} \cdot 112\text{ ns}$, i.e., ~21.5 µs for 192 px, ~7.2 µs for 64 px), plus per-step handshake overhead (~500 ns):
     $$T_{\text{est}}(b) = \text{rows} \cdot \sum_{p=0}^{b-1} \left(\max(\text{lsb\_ns} \cdot 2^p,\; t_{\text{shift}}) + 500\text{ ns}\right)$$
   - Target peak row duty:
     $$D_{\text{target}} = \frac{\text{drive} \cdot (2^{\text{pwm\_bits}} - 1) \cdot \text{lsb\_ns}}{T_{\text{est}}(\text{pwm\_bits})}, \quad \text{drive} = \frac{\text{brightness}}{254.0}$$
2. **Fixed-point convergence (at most `pwm_bits` iterations, pure integer/float math at init):**
   - Start with `active_bits = pwm_bits`, `eff_drive = drive`.
   - Find the smallest `active_bits` (`1 <= active_bits <= pwm_bits`) such that the compensated peak LUT value:
     $$V_{\max}(\text{active\_bits}) = \left\lfloor \frac{D_{\text{target}} \cdot T_{\text{est}}(\text{active\_bits})}{\text{lsb\_ns}} + 0.5 \right\rfloor$$
     fits strictly inside `active_bits` (`V_max <= (1u << active_bits) - 1u`).
   - Special case `brightness == 0`: keep `active_bits = 1` (minimal blank scan, zero light, fast clean shutdown).
   - Preserve shadow fidelity floor: never drop below a configurable floor (default `min_active_bits = min(pwm_bits, 8)` unless `brightness == 0`) so low-brightness dark gradients retain smooth CIE/gamma steps.
3. **Single source of truth for `active_bits`:**
   - Add a pure helper in `include/weighted_bcm.h` / `src/weighted_bcm.c`:
     ```c
     typedef struct {
         uint32_t active_bits;     /* 1..pwm_bits; guaranteed >= all set bits in LUT */
         float effective_drive;    /* duty-compensated linear drive in [0, 1] */
         uint32_t max_lut_value;   /* max value emitted across all 3 channels */
     } h75_weighted_trim_plan;

     h75_status h75_weighted_compute_trim(const hub75_display_t *display,
                                          h75_weighted_trim_plan *plan);
     ```
   - When `display->auto_trim_dark == false`: returns `active_bits = display->pwm_bits`, `effective_drive = brightness / 254.0f` (exact identity with current behavior).
   - When `display->auto_trim_dark == true`: computes `(active_bits, effective_drive)` once at LUT/scanner/PIO startup.
4. **Lockstep propagation across all 4 components:**
   - **LUT (`src/weighted_bcm.c`):** `h75_weighted_lut_build()` uses `plan.effective_drive` and sets `lut->active_bits = plan.active_bits` (asserting every entry `<= (1u << active_bits) - 1u`).
   - **Encoder (`src/weighted_bcm.c`, `src/pixels.c`):** `h75_weighted_encode_scan_order()` only loops `p = 0 .. active_bits - 1` (also reducing `sink_main` encoding CPU time proportionally!).
   - **CPU3 RIO Scanner (`src/weighted_rio.c`):** builds `schedule[]` via `h75_weighted_build_plane_slices(active_bits, lsb_ns, width, video_record, ...)` — composes cleanly with width-scaled `--video-record`!
   - **RP1 PIO Hardware OE (`src/pio_oe.c`):** calls `h75_pio_oe_build_table(width, rows, active_bits, lsb_ns, plane_major, video_record, ...)` so the PIO DMA table has the exact same step count and durations as `h75_weighted_rio`.
   - **Buffer pool (`src/runtime.c`):** `rio_scan_pool` allocates for `planes = active_bits` (smaller cache footprint, fits even more comfortably in Pi 5 L2 cache).

---

## 3. RT-Throttle Pause Threshold Check (`src/gpio_rt.c`)

### Problem
`h75_gpio_rt_apply()` only checks `if (frame_pause_us == 0)` when kernel RT throttling (`sched_rt_runtime_us < sched_rt_period_us`) is enabled. A small positive pause (like `--frame-pause-us 80` on a `990000/1000000` system at 90 Hz) silently fails to keep CPU3 below the RT runtime cap.

### Changes
1. Extend `h75_gpio_rt_apply()` (or add an estimated cycle duration parameter `uint32_t est_cycle_us`) in `include/gpio_rt.h` and `src/gpio_rt.c`:
   - Read `/proc/sys/kernel/sched_rt_runtime_us` and `/proc/sys/kernel/sched_rt_period_us` (already supported via fake hooks in `tests/unit/fake_gpio_rt.c`).
   - When `rt_enabled && rt_runtime_us > 0 && rt_runtime_us < rt_period_us`:
     - Compute minimum safe pause per cycle:
       $$\text{min\_pause\_us} = \left\lceil \frac{\text{est\_cycle\_us} \cdot (\text{rt\_period\_us} - \text{rt\_runtime\_us})}{\text{rt\_runtime\_us}} \right\rceil$$
     - Add a 20% safety margin (`recommended_us = min_pause_us + min_pause_us / 5 + 10`) to account for timer jitter and faster-than-estimated scan cycles.
     - If `frame_pause_us < min_pause_us`, print a clear, actionable notice to `stderr`:
       ```
       [hub75] notice: SCHED_FIFO(80) active with RT throttling (990000/1000000 us);
       frame_pause_us=80 is below the ~112 us/cycle required at ~90 Hz (recommended >= 145 us)
       to avoid periodic 10 ms throttle stalls.
       ```
2. Record `recommended_pause_us` in `h75_gpio_rt_state` so unit tests (`tests/unit/test_gpio_rt.c`) can assert the exact math across `950000/1000000`, `990000/1000000`, and `-1` (throttling disabled).

---

## 4. PIO DMA Feeder Hardening (`src/pio_oe.c`)

### Changes
1. **Increase TX DMA bounce buffers (`buf_count`):**
   - In `src/pio_oe.c`, bump `PIO_IOC_SM_CONFIG_XFER_V2` `buf_count` from `3` → `4` (maximum `DMA_BOUNCE_BUFFER_COUNT` in `rp1-pio.ko` is `4`), and `CONFIG_XFER32` fallback from `2` → `4`.
   - Memory cost on 16 KiB-page Pi 5 kernel: `4 × 16 KiB = 64 KiB` total coherent DMA RAM, giving ~44 ms of continuous DMA headroom (~4 full frames at 90 Hz, or ~10 frames when trimmed to ~230 Hz).
2. **Best-effort feeder thread priority (non-root friendly):**
   - Inside `pio_oe_feeder_main()` (still pinned strictly to CPUs `0..2`, never CPU3):
     - Attempt low-priority `SCHED_FIFO` (e.g. priority `20`, strictly below scanner priority `80`) via `pthread_setschedparam()`; if `EPERM`, silently ignore (the main scanner already prints the non-root privilege notice) so normal non-root operation continues unaffected.
   - Prevents heavy FFmpeg video decoding or shader compilation on CPUs 0–2 from preempting the lightweight DMA refill ioctl.
3. **Feeder telemetry counters:**
   - Add `atomic_uint_fast64_t dma_xfers` and `atomic_uint_fast64_t dma_underruns` (checking `PIO_IOC_SM_FIFO_STATE` on startup/teardown or `xfer` timing anomalies) in `h75_pio_oe`, optionally exposed in `h75_stats` and `--verbose` dashboard for live diagnostics.

---

## 5. ABI, CLI, Python & Documentation Touchpoints

| Layer | Files | Changes |
|---|---|---|
| Core BCM & Trim | `include/weighted_bcm.h`, `src/weighted_bcm.c`, `src/pixels.c` | Add `h75_weighted_trim_plan`, `h75_weighted_compute_trim()`, `active_bits` in LUT and scan-order encoder |
| Scanner & PIO | `include/weighted_rio.h`, `src/weighted_rio.c`, `include/pio_oe.h`, `src/pio_oe.c` | Pass `active_bits` into `h75_weighted_build_plane_slices()` & `h75_pio_oe_start()`, bump `buf_count = 4`, elevate feeder prio |
| RT Validation | `include/gpio_rt.h`, `src/gpio_rt.c` | Add `est_cycle_us` check & actionable warning when `frame_pause_us < min_pause_us` |
| Public C ABI | `include/hub75gpu.h`, `include/hub75_runtime.h`, `src/util.c`, `src/runtime.c`, `src/rpihub75.c` | Bump `HUB75_RUNTIME_ABI` to `7`, add `bool auto_trim_dark` in `h75_config` & `hub75_display_t`, expose `uint32_t active_pwm_bits` in `h75_stats` |
| C CLI & Dashboard | `examples/runtime_demo.h` | Add `--auto-trim-dark` flag, validation (weighted modes only), `--help` text, and show `active bits X/Y` in `--verbose` dashboard |
| Python Bindings | `python/hub75gpu/{_native.c,__init__.py,__init__.pyi,__main__.py}` | Expose `auto_trim_dark: bool = False`, `active_pwm_bits` stat, and `--auto-trim-dark` CLI flag |

---

## 6. Pin-Free Verification & Hardware Validation Plan

### Automated Pin-Free Tests (Zero GPIO / Zero `/dev/pio0`)
1. `tests/unit/test_weighted_bcm.c`:
   - Verify `h75_weighted_compute_trim()` identity when `auto_trim_dark == false`.
   - Sweep `brightness = 0..254`, `pwm_bits = 1..11`, CIE & gamma curves: verify `lut->channel[c][i] <= (1u << active_bits) - 1u`, verify duty-cycle match within ±2%, and verify `brightness == 64` at 11 bits trims to `<= 9` active bits.
2. `tests/unit/test_weighted_rio.c` & `tests/unit/test_pio_oe.c`:
   - Verify `active_bits` lockstep between `h75_weighted_rio.steps` and `h75_pio_oe.steps` both with and without `--video-record`.
   - Verify `fake_pio_oe.c` observes `buf_count == 4` and clean teardown.
3. `tests/unit/test_gpio_rt.c`:
   - Test `frame_pause_us = 80` vs `150` against `990000/1000000` at 11.1 ms cycle (~90 Hz) and 4.2 ms cycle (~238 Hz); verify warning triggers below threshold and stays silent above threshold.
4. `tests/unit/test_runtime.c`, `python/tests/{test_abi.py,test_runtime.py,test_runtime_demo_cli.py,clean_install.py}`:
   - Verify ABI 7, `auto_trim_dark` rejection on `equal-slot`, acceptance on weighted modes, and `active_pwm_bits` stat reporting.
5. Run ASan/UBSan on `test_weighted_bcm`, `test_weighted_rio`, `test_pio_oe`, and `test_gpio_rt`, plus full `make test libgpu example-runtime`, GPU Python extension rebuild (`HUB75_BACKEND=gpu`), `make test-runtime-cli`, `make test-python`, and `HUB75_TEST_GPU=1 test_content.py`.

### User Hardware Validation (Before / After Comparison)
Compare on the 3×3 192×192 HUB75 rig with a phone camera (30/60 fps & slow-mo):
```bash
# Baseline (--pio-oe + --video-record, no trim):
sudo ./build/release/example_runtime --verbose --output-mode weighted-bcm-plane-major \
  --pwm-bits 11 --pwm-lsb-ns 130 --brightness 64 --width 192 --height 192 \
  --fps 80 --frame-pause-us 150 --shader-aa fxaa --file ./shaders/voxel1.glsl \
  --pio-oe --video-record

# With Option #2 (--auto-trim-dark):
sudo ./build/release/example_runtime --verbose --output-mode weighted-bcm-plane-major \
  --pwm-bits 11 --pwm-lsb-ns 130 --brightness 64 --width 192 --height 192 \
  --fps 80 --frame-pause-us 150 --shader-aa fxaa --file ./shaders/voxel1.glsl \
  --pio-oe --video-record --auto-trim-dark
```
Confirm:
- Visual brightness closely matches baseline (`--brightness 64`).
- Dashboard reports trimmed `active bits` (e.g., `9/11`), ~2× higher base panel refresh Hz, and zero RT-throttle warnings.
- Smooth shadow gradients, zero rolling-shutter flicker on camera video, and clean Ctrl+C shutdown.
