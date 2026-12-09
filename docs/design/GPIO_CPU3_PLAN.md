# Plan: mandatory CPU3 affinity for physical GPIO output

## Goal and decision

Make CPU3 a mandatory native invariant for every supported application GPIO
scanner, whether called from C or Python. Remove the configurable GPIO CPU
option instead of merely changing its default.

**Original planning note:** writing this plan did not change production code,
public API, affinity, kernel or system settings. The implementation follow-up
at the end records subsequent code changes and pin-free validation.

The retained output baseline is commit `9ffa8d8`: fixed-eight-pixel
shift/exposure overlap, working weighted CIE and corrected row addressing.
Do not reintroduce the reverted adaptive-burst optimization in this work.

## 1. Required behavior

- Physical GPIO output always executes with the scanning thread's effective
  affinity mask exactly `{3}`. No CLI argument, config value, environment
  variable or default may select another CPU or disable pinning.
- Apply this to weighted BCM and equal-slot output, native runtime and legacy
  C display entry points, on every currently supported physical Pi backend.
- Enforce the policy in native C, not in Python: the Python wrapper, `./example`,
  `./example --runtime`, and other native clients must inherit the same rule.
- Pin before configuring GPIO or entering scanner initialization/output loops.
  Do not report GPIO startup ready until mandatory affinity succeeds.
- If CPU3 is offline, absent, prohibited by a cpuset/cgroup, or affinity setup
  fails, fail physical startup. Never silently scan on another CPU.
- Offscreen rendering, library import, configuration validation, shader/video
  rendering, RGBA/encoded mapping and producer threads must not be pinned.
- Do not inspect or update affinity inside pixel bursts, row/plane loops or
  full-cycle frame-adoption helpers. This is startup/lifecycle work only.

### Affinity is not isolation configuration

CPU3 is selected to match the existing deployment isolation profile. Setting
thread affinity does not disable IRQs, guarantee zero interrupts, or establish
full-dynticks isolation. Those are separate system settings already configured
on this Pi; this change must not alter or recreate them.

Continue launching applications with `taskset -c 0-2` so other threads inherit
CPUs0–2. The scanner then explicitly sets its own mask to CPU3. A taskset mask
is not a cgroup cpuset boundary: expansion to CPU3 can succeed under taskset,
but must fail if a cpuset actually prohibits CPU3.

This request does NOT imply globally moving existing tasks/IRQs, changing all
worker-thread masks, or automatically pinning an entire process to CPU3.

## 2. Inspected current implementation

- `include/hub75_runtime.h`: runtime ABI 2; `h75_config.gpio_cpu` is public,
  with `-1` meaning unchanged affinity.
- `src/runtime.c`: defaults/validation reference that field; `gpio_main()`
  conditionally calls `pthread_setaffinity_np()` before `configure_gpio()`.
  Startup already waits for GPIO readiness and handles worker failures.
- `src/rpihub75.c`: `hub75_display_run()` only calls `cpu_affinity(3)` when
  `HUB75_LEGACY_RT` is set. Its debug message incorrectly implies pinning is
  unconditional. Direct `hub75_display_run_pi4()` entry also needs coverage.
  Both weighted dispatch paths reach the private `legacy_weighted_run()`.
- The legacy example creates its mapper during scene binding and its renderer
  before entering `hub75_display_run()`. Its calling/main thread then becomes
  the scanner; it is not necessarily a separate pthread.
- `src/lowlevel.c`: existing affinity helpers either terminate on failure or
  print errors directly. Do not couple mandatory affinity to the legacy
  governor/RT-budget/memory-locking policy.
- Python exposes `gpio_cpu` through the frozen dataclass, type stub, native
  config parser, CLI and documentation. Python is not the underlying source
  of the current scanner-affinity behavior; native C already implements it.
- Native RAM-model tests currently skip actual affinity on most paths with
  `gpio_cpu=-1`. Removing that escape requires proper syscall mocks, not
  accidentally pinning automated test workers to real CPU3.

## 3. Add one shared, narrowly scoped native helper

Introduce a private helper, for example `src/gpio_affinity.c` and
`include/gpio_affinity.h`, used by runtime and legacy entry points.

Responsibilities:

1. Build a singleton CPU mask containing logical CPU 3 only.
2. Call `pthread_setaffinity_np(pthread_self(), ...)` for the CURRENT thread.
3. Read back the mask with `pthread_getaffinity_np()` and verify it is exactly
   `{3}`; do not merely check the processor on which the thread was sampled.
4. Return a status/error to the caller. pthread functions return error numbers;
   report those with `strerror(rc)`, not a possibly unrelated `errno`.
5. Clearly identify mandatory GPIO CPU3 affinity in failure messages.

Use one private constant for CPU3. Do not expose a replacement option, mutable
variable, environment override or runtime fallback. Do not call `exit()`,
change scheduling class/priority, lock memory, write governor/RT settings,
change IRQ masks or configure GPIO in this helper.

Add the helper to the common native build so CPU and GPU libraries behave
identically. Keep it out of the public API function table. Provide compile-time
fake affinity operations for tests; production has real startup syscalls and
no test callbacks in the pixel kernel.

## 4. Integrate with native lifecycle

### Embedding runtime / Python / C runtime example

In `src/runtime.c:gpio_main()`:

- Replace the configurable conditional with an unconditional helper call for
  physical scanner startup, after the existing stop check and before
  `configure_gpio()`.
- On failure, preserve recoverable runtime behavior: store an `H75_IO` worker
  error, request stop, mark GPIO done and return without setting GPIO ready.
- Preserve `h75_runtime_start()` failure propagation, worker joins, safe output
  cleanup and hardware-lock release. A subsequent fresh runtime must not be
  blocked by a leaked physical ownership claim.
- Existing hardware mapping/lock acquisition can remain in the caller. Do not
  pin the creator thread during `physical_open()` or config validation: that
  would affect worker inheritance and Python's main thread.
- An early cancellation must not configure GPIO or expose a frame. A failed
  affinity operation may still use existing safe blank-only shutdown cleanup;
  do not claim that no register write whatsoever is possible during cleanup.

### Legacy C entry points / ordinary `./example`

- Enforce the same helper at the actual scanner entry before GPIO configuration
  or mapping/output setup. Cover `hub75_display_run()` and the directly callable
  `hub75_display_run_pi4()`, including both weighted dispatch paths.
- Ensure nested dispatch is covered without allowing a bypass. Calling the
  helper twice through nested entry points is idempotent, but prefer a small
  internal checked-dispatch structure if it avoids duplication without a
  broader scanner rewrite.
- The caller may itself be the scanning thread. Save its original mask before
  pinning and restore it after scanning has stopped and output/ownership cleanup
  completes, including failure paths. While it is scanning, CPU3 is mandatory.
  Do not capture the original mask after an old conditional pinning call.
- Agreed failure policy: if restoring the caller mask fails, report the error
  on **stdout** and propagate failure to the example's nonzero exit status;
  never terminate an embedding process.
- Remove the `HUB75_LEGACY_RT` dependency for choosing scanner affinity and fix
  the misleading startup log. Do not enable that environment variable or its
  unrelated host tuning as part of mandatory CPU3 policy.
- On affinity failure, print an actionable error, request scene stop so renderer
  and mapper can exit, and return through legacy cleanup. Do not hang or
  terminate an embedding process via the old fatal affinity helper.
- Account explicitly for the legacy `void *` run return convention. If a
  nonzero example exit code requires a small status-reporting adapter, implement
  and test that adapter rather than treating an ordinary NULL return as proof
  of successful output. Avoid redesigning the public function table for this.
- Keep producers created before the legacy scanner pin; do not pin main at
  program entry and accidentally make render/mapper threads inherit CPU3.

## 5. Remove configuration and handle compatibility deliberately

### Native API

Preferred clean removal:

- Delete `gpio_cpu` from `h75_config`, default initialization and validation.
- Bump `HUB75_RUNTIME_ABI` from **2 to 3** and update the runtime build identity.
  Require native clients and Python extensions to rebuild together.
- Preserve the Python extension's import-time runtime ABI check and add/update
  mismatch tests. Do not rely only on `sizeof(h75_config)`: padding can conceal
  layout changes even when a field has been removed.
- Review public version documentation. Do not automatically bump the unrelated
  legacy `hub75gpu_t` function-table API if its table/display layout is unchanged;
  distinguish that version from the embedding runtime ABI in migration notes.
- Do not silently accept and ignore an old CPU-selection setting. An ABI-2
  client is not a supported way to override the mandatory policy.

No new `--gpio-cpu` option is added to either C example path.

### Python

Remove all public/configuration exposure of GPIO CPU selection:

- `python/hub75gpu/__init__.py`: remove `DisplayConfig.gpio_cpu`.
- `python/hub75gpu/__init__.pyi`: remove the field from the type stub.
- `python/hub75gpu/_native.c`: remove config-dictionary handling for `gpio_cpu`.
- `python/hub75gpu/__main__.py`: remove `--gpio-cpu`, its validation and forwarding.
- Old Python constructor/native dictionary keys must fail clearly as unknown
  options; the old CLI flag must produce argparse's unknown-option error before
  constructing a display. No hidden compatibility switch.

All physical Python output then follows mandatory native CPU3 policy without
Python affinity calls. Offscreen behavior stays portable and unaffected.

## 6. Hardware-free tests

Use fake set/get-affinity operations in test builds so normal automated suites
neither touch GPIO nor modify the host's actual CPU3 affinity/isolation policy.
Ensure RAM-model runtime tests link the TEST helper rather than accidentally
calling the production helper inside a shared library.

Required coverage:

- Helper requests exactly `{3}` for the current/scanning thread; verifies mask.
- Set-affinity failure, get-affinity failure and incorrect read-back mask all
  fail closed. No silent fallback to CPUs0–2 or all CPUs.
- Runtime RAM models: mandatory affinity occurs in the GPIO worker, not the
  caller, producer or mapper, for Pi3/4/5 equal-slot and Pi5 weighted output.
- Affinity completes before GPIO configuration/readiness/exposure; failures do
  not report ready or expose a frame. Existing failure stage 10 must exercise
  the unconditional policy rather than setting `c.gpio_cpu=0` to reach it.
- Worker error propagation, stop-before-first-frame, cleanup, joins, physical
  lock/claim release and fresh-runtime startup after failure remain correct.
- Legacy weighted and equal-slot entry points cannot bypass CPU3 policy;
  failure requests scene stop, and saved caller affinity is restored on exit.
- Offscreen CPU, shader/video and import-only tests make zero affinity requests,
  including on hosts without CPU3 or hosts restricted by a cpuset.
- Python dataclass/native parser/CLI no longer accept CPU selection. Update
  forwarding/default/help tests; keep topology/output/brightness checks intact.
- Runtime ABI-3 matching imports succeed; mismatched ABI builds fail before
  config/table-by-value use. Review `python/tests/clean_install.py` fixtures.
- Existing row-address, LUT, queue publication-gap, immutable staging,
  full-cycle adoption, fixed-eight-pixel overlap and cancellation tests pass.

Update Makefile test targets and source-distribution inputs for any new helper
unit test. Do not add automatic physical GPIO or real-affinity tests to `make test`.

## 7. Documentation and migration

Update `python/README.md`, root `readme.md`, example help/comments, relevant
plan documents and current diagnostic instructions:

- Physical scanners always use CPU3; this is not an opt-in default.
- No `gpio_cpu` constructor argument or `--gpio-cpu` flag remains.
- Native clients/extensions must rebuild for runtime ABI 3.
- Continue using `taskset -c 0-2` for the other application threads.
- CPU3 isolation/IRQ handling remains an explicit system deployment prerequisite,
  not something this library configures or claims to guarantee.
- Physical startup fails if CPU3 cannot be selected; offscreen works normally.
- Clearly label historical command snippets containing the removed flag rather
  than presenting them as runnable current instructions.

New Python command after implementation:

```bash
taskset -c 0-2 env PYTHONPATH=python python3 -m hub75gpu \
  --mode shader --file shaders/motion_coherence.glsl \
  --gpio \
  --output-mode weighted-bcm --pwm-bits 11 --pwm-lsb-ns 130 \
  --color-curve cie --brightness 64 \
  --width 192 --height 192 --panel-width 64 --panel-height 64 \
  --chains 3 --ports 3 --fps 80 --seconds 20
```

This command is for user-operated verification AFTER implementing the plan;
writing the plan must not launch it.

## 8. Build and acceptance

Preserve the GPU-enabled private Python renderer:

```bash
make test libgpu example example-runtime CFLAGS_CPU= -j2
(cd python && HUB75_BACKEND=gpu python3 setup.py build_ext --inplace)
PYTHONPATH=python python3 -c 'import hub75gpu as h; print(h.capabilities())'
make test-python
taskset -c 0-2 env PYTHONPATH=python HUB75_TEST_GPU=1 \
  python3 -m unittest discover -s python/tests -p test_content.py -v
```

Verify the extension actually loads the rebuilt private GPU library and reports
runtime ABI 3 with shader/video support retained. Re-run scanner sanitizers if
lifecycle integration affects their build.

User-operated acceptance, separately from automated tests:

1. Run ordinary legacy `./example`, `./example --runtime` and Python physical
   output without any GPIO CPU option or `HUB75_LEGACY_RT` dependency.
2. Read `/proc/<pid>/task/<tid>/status` affinity masks while running. The scanner
   must have `Cpus_allowed_list: 3`; application workers launched with taskset
   must retain CPUs0–2. Distinguish thread IDs/roles; a sampled `psr` is not proof
   of an affinity mask. In legacy mode the main thread may be the scanner.
3. Confirm clean stop and caller-mask restoration for the legacy path.
4. Confirm expected color, row placement, motion and roughly baseline refresh;
   this policy change is not itself a promise of a refresh-rate improvement.
5. Do not alter IRQs, kernel settings or RT budgets to make a failed test pass.

## Preserved scope / repository caution

Do not change CIE/gamma curves, brightness scaling, row addressing, scan timing,
fixed-eight-pixel overlap, queue/frame ownership, kernel selection, IRQ masks,
RT budgets, governors, watchdogs or boot files. Do not add global worker-affinity
management under the guise of pinning only the scanner.

The inspected repository has no tracked files under `tests/` despite tracked
Makefile/setup.py references to them. Preserve all untracked work. Review and
track required sources/docs before committing implementation; do not blindly
stage binaries, caches, captures or unrelated experiments with `git add .`.

## Implementation follow-up

Implemented mandatory, verified CPU3 affinity in `src/gpio_affinity.c` and native
runtime startup. `src/legacy_scan.c` guards both public legacy scanner entry
points before dispatch, preserving/restoring the original caller mask after
scanner cleanup; unchecked dispatch symbols are hidden. Legacy failures return
non-NULL, stop the scene, and print affinity diagnostics to stdout, including
restoration errors. `./example` maps this status to a nonzero exit after joining
producers. No function-table layout/version change was required.

Removed CPU-selection fields/parser/CLI exposure and bumped embedding runtime
ABI/build identity to 3. The GPU private Python renderer remains enabled.
Compile-time fake affinity syscalls cover helper, runtime RAM models and actual
legacy dispatch; automated tests never select real CPU3 or drive physical GPIO.
The fixed-eight-pixel weighted scanner, CIE/LUT, row addressing, queue ownership
and host/system configuration were not changed.

Pin-free validation:
- `make test libgpu example example-runtime CFLAGS_CPU= -j2`: passed.
- GPU in-place Python rebuild: passed; private `.libs/librpihub75_gpu.so` was
  confirmed in `/proc/self/maps`, reporting runtime ABI 3, shader/video enabled.
- `make test-python`: 79 tests passed, 8 skipped (optional/opt-in features).
- Opt-in offscreen GPU/content suite under `taskset -c 0-2`: 13 tests passed.
  ABI/offscreen guard tests also passed with EGL enabled: the same media tests
  run in a subprocess that fails immediately if the affinity helper is called.
- ASan+UBSan helper, runtime, legacy lifecycle and weighted scanner tests: passed
  with a separately instrumented CPU support library and fake affinity/RAM GPIO.
- Source distribution includes all new helper/lifecycle/test sources; extracted
  helper, legacy and runtime tests passed. Full clean wheel/venv checks were not
  rerun.

Physical startup/masks, color/motion/refresh and legacy caller-mask restoration
on actual hardware remain **user-operated acceptance**, not claims established
by these software tests. No physical output or host-tuning command was launched.
