# Plan: high-performance Python library support

## 1. Goal and guiding decision

Provide a supported Python library for configuring and controlling HUB75 displays without moving rendering or timing-critical work into Python.

**Recommendation:** evolve the existing CPython C extension into a thin, typed interface over an improved C runtime. Python should describe content, submit bulk updates, and manage application logic. The C library should own resource management, rendering loops, frame pacing, image processing, RGB-to-BCM conversion, and GPIO output. GPU work remains in the existing OpenGL ES implementation.

This document is an implementation plan, not an implementation or a claim that the proposed APIs already exist. Names in examples and proposed file layouts are provisional.

### Success criteria

- Shader/video playback and retained text/scene animations continue without any per-frame Python callback.
- CPU drawing supports whole images, reusable drawing batches, and whole-scene rendering; Python pixel loops are never the recommended fast path.
- Long native operations and waits release the GIL safely. Unrelated Python threads can run while content renders.
- Errors raise Python exceptions rather than terminating the interpreter.
- Startup, interruption, partial failure, and shutdown have deterministic, tested ownership rules.
- CPU-only installations do not require GPU/FFmpeg dependencies. GPU builds expose their capabilities explicitly.
- Native C applications continue to work and share the same implementation as Python applications.

## 2. Repository assessment

The repository already has substantial reusable native functionality. The missing work is not a Python renderer; it is a safe native runtime and a maintained binding layer.

| Area | Current implementation and implications |
| --- | --- |
| Python prototype | `python/hub75gpu_py.c` exposes capsules and module-level functions. It references obsolete `scene_new()`, `hub75gpu()`, `scene_new`/`scene_*` API-table fields, and `render_scene`. The current names include `hub75_display_new()`, `hub75_api()`, `scene3d_*`, and `render_scene3d`. Primitive argument lists have also changed, and `pixel` now takes `RGBA`, not `RGB`. Repairing these mismatches alone will not produce a complete library. |
| Configuration/startup | `hub75_display_new()` in `src/util.c` creates configuration with zero ports/chains. `hub75_display_bind_scene()` in `src/rpihub75.c` validates, allocates buffers, starts the mapper, and sets global shutdown state. `example.c` separately starts content rendering and calls the GPIO loop. The Python prototype neither configures this lifecycle nor starts display output. |
| Native drawing | `include/hub75gpu.h` and `src/api.c` already provide primitives, gradients, cameras, meshes, 3D lighting/rendering, and SDF text wrappers. Reuse these implementations rather than duplicating their algorithms in the extension. |
| Context selection | `hub75_api()` sets thread-local display context; scene3D selection is also thread-local. The prototype's global `g_api_inited` is not evidence that the current calling thread has a valid context. A table of function pointers does not bind a display permanently. |
| Frame handoff | `api_frame_begin()` borrows a writable mapper-ring slot and changes `frame_buffer.data`/`image`; `api_frame_end()` commits it. These are producer leases, not permanently owned Python framebuffers. Timeouts currently reuse unrelated error codes and can involve repeated waits. The GPIO loops also call `spsc_pop_ptr_begin()` again while holding their initial pop reservation, then commit a pointer still used for scanning; this violates the ring lease protocol and can expose that slot to producer reuse. |
| Shutdown | `hub75_display_request_shutdown()` currently calls `hub75_display_wait()`, which joins mapper/render threads. It is not merely a nonblocking request, can self-join when called from a worker, and does not track/join a separately created GPIO thread. |
| Fatal errors/signals/tuning | `die()` in `src/util.c` requests shutdown and calls `exit(1)`. Configuration, GPIO setup, and shader initialization can reach it. `signal_handler_install()` in `src/lowlevel.c` installs process-wide handlers using global state. Native RT setup can also lock process memory, change a CPU governor, and disable system RT throttling. These behaviors must not be inherited silently by an embedded Python library. |
| Ownership | The binding leaks many capsules and does not retain objects/transforms added to a scene. Scene instances borrow object/transform pointers. `object_free()` and `api_object_scene_free()` already exist, but the latter does not free its Z-buffer. Display destruction needs a comprehensive native API. |
| Global caches | Pixel conversion and pacing have static state; TLS alone does not make the complete library safe for multiple displays or repeated reconfiguration. `calculate_fps()` uses shared static timing state. Audit native caches and allocations before promising independent sessions. |
| Video path | `src/video.c` currently changes display stride to RGB24 and calls BCM conversion directly rather than following the usual RGBA mapper queue. Integrating this path must preserve one producer per queue and avoid concurrent conversion/cache access. |
| Packaging | `python/setup.py` and `python/Makefile` link the CPU library using a checkout-relative `$ORIGIN/..` path. There is no modern build configuration or installed-package native-library strategy. The root Makefile already separates common and GPU sources; use that separation. |
| Tests | Existing unit tests and pin-free hardware models provide useful patterns, but the root `make test` target is a placeholder. `test-sampler` currently references a missing `tests/unit/test_sampler.c`. Python support needs its own automated native/binding/package test targets. |

**Completed sub-agent reviews:** two separate read-only agents independently reviewed (1) native architecture, lifecycle, and performance and (2) Python binding correctness, packaging, and tests. Both recommended native lifecycle/error hardening before binding expansion, coarse C operations, typed ownership, and safe bulk copies rather than unrestricted ring views. The native reviewer additionally identified the GPIO consumer lease violation and system-wide tuning side effects; the Python reviewer identified stale wrapper signatures, borrowed-resource lifetime bugs, and installed-package/ABI hazards. These findings are incorporated below and were cross-checked against the relevant source. No hardware was activated.

## 3. Proposed architecture

```text
Python application
    configuration, application decisions, infrequent content/state changes
             |
Python package: hub75gpu
    small convenience layer, enums, exceptions, typing, documentation
             |
CPython extension: hub75gpu._native
    argument validation, Python/native ownership, buffer protocol, GIL boundaries
             |
Shared C library
    display lifecycle + content control + bulk submission + native render loops
    existing 2D/3D/SDF/compositor/GPU/video implementations
             |
    RGBA frame queue -> RGB-to-BCM mapper -> BCM queue -> GPIO scan thread
```

### Responsibilities

**Python/package:** ergonomic constructors/context managers, translating arguments, optional NumPy/Pillow adapters, and coarse control. No mandatory NumPy, Pillow, Cython, or C++ dependency.

**Extension:** typed handles and property access, exception translation, strong references/GC integration, `Py_buffer` acquisition/release, and minimal dispatch. Keep reusable computation in the C library, not hidden exclusively in binding code. Continue with the CPython C API rather than replacing the prototype with a large `ctypes` wrapper; batching and lifetime design matter more than the choice of wrapper technology alone.

**C library:** validation and allocation, resource destruction, bounded queues, timestamps and pacing, retained state/animation evaluation, rendering/compositing, decoding/scaling, LUTs/dithering/tone mapping, and hardware operation. Preserve SIMD paths and project float32/GLSL `mediump` conventions.

### Three explicit content modes

1. **Manual CPU frames:** one designated Python producer acquires a frame transaction, calls native bulk drawing/image/scene operations, and submits it. The mapper and GPIO threads remain entirely native. A Python frame loop is available, but is not required for autonomous content.
2. **Native retained rendering:** Python configures a draw list, text/layer arrangement, or scene and starts a C-owned render loop. C performs frame acquisition, time-based updates, rendering, and pacing. Python sends occasional state changes.
3. **Native shader/video playback:** Python passes paths/options and controls playback; the existing GPU/FFmpeg engines do the continuous work. No frames round-trip through Python.

A display has only one active content producer. Reject incompatible manual-frame calls during native playback. Mode transitions must stop/join the previous producer before another starts. Do not turn an SPSC queue into an accidental multi-producer queue by adding Python access.

For the first supported release, allow **one active physical display session per process**, plus isolated offscreen resources where verified. Use a native process-wide guard and a documented interprocess hardware lock. Multiple independent physical sessions, subinterpreters, and free-threaded Python are not promised until native global state is removed or isolated.

## 4. Native prerequisites: safety before bindings

### 4.1 Add a recoverable lifecycle API

Introduce an opaque runtime/session handle alongside the existing configuration and API table. Proposed operations include config validation, create/initialize, start, request-stop, wait, destroy, capability query, and error query. Configuration must be structured, not implemented by constructing CLI arguments or calling `getopt` inside Python.

- Separate validation/allocation from thread creation and hardware activation.
- Use a state machine such as `CREATED -> INITIALIZED -> RUNNING -> STOP_REQUESTED -> STOPPED -> CLOSED`, with explicit error states and a valid close path from every partial state.
- Return status plus useful error details; add distinct invalid-state, timeout, unsupported-feature, I/O, and cancellation errors rather than reusing coordinate/OOM codes.
- Remove `die()`/`exit()`/unrecoverable assertions from every Python-reachable failure path, including GPU compilation/device setup. CLI wrappers may still print errors and choose an exit status.
- Check allocation results, checked size arithmetic, alignment constraints, pthread/semaphore creation, device mappings, and file opens before use.
- Start the GPIO scanner on a dedicated native thread rather than changing the Python main thread's affinity/scheduling. Track every started thread and startup readiness/error status.
- Make stop requests nonblocking: set state and wake/break pending operations. Join only from a valid external caller; never join the current worker.
- Preserve Python's signal handlers. Python `KeyboardInterrupt` plus context-manager cleanup is the normal integration. Use interruptible/timed native waits and `PyErr_CheckSignals()` between waits where needed.
- Ensure local video reads and pacing can observe stop. A wait timeout must leave live resources valid; it must never free memory still used by a worker. Network streams are deferred unless interruptible FFmpeg I/O is explicitly implemented.
- Initialize the first-frame pointer explicitly and handle stop before the first acquisition; both GPIO loops currently have an uninitialized pointer on that path.
- Blank/disable output safely on stop or failure and release the hardware lock. Physical scanner affinity is now mandatory CPU3 in native startup (runtime ABI 3); see `GPIO_CPU3_PLAN.md`. Keep unrelated scheduling/host tuning opt-in. Offscreen/producer threads are not pinned. Do not silently write system CPU-governor/RT-throttling settings or call process-wide `mlockall()` from normal library startup; keep host tuning in explicit deployment tooling. Library import must never activate GPIO, install handlers, or tune the machine.

Initially make a closed/stopped `Display` one-shot: construct a new session to start again. Still test repeated create/start/close cycles. Reusing the same runtime after stop can be added only after its reset semantics are proven.

### 4.2 Fix native allocation and lease ownership

- Separate owned framebuffer allocations from transient `frame_buffer.data`/`image` aliases into ring slots. Never `free()` an interior ring pointer; eliminate overwritten/lost allocation ownership during frame acquisition.
- Destroy rings with their semaphore-aware destructor after all producers/consumers finish, rather than raw `SAFE_FREE`.
- Free scene Z-buffers, mesh suballocations, text/font/image resources, caches/LUTs, GPU/FFmpeg contexts, jitter buffers, mappings, and descriptors through matching destructors.
- Add public camera/transform destruction helpers to pair with constructors, even if the current implementation uses `free()` internally.
- Document owned versus borrowed pointers, including scene instance meshes/transforms and text's font dependency. Add native retain/release or equivalent runtime-owned references wherever a worker may outlive a Python call.
- Move pixel mapper scratch buffers/LUTs and frame pacing into runtime-owned state, or reset and serialize them correctly. Sequential sessions with different sizes/settings must not reuse stale allocation sizes or color state.
- Provide explicit frame acquire/submit/**cancel** operations with deadlines and state checks. Cancellation must return the reserved queue token exactly once on exceptions, interruption, or aborted frames. The existing internal SPSC cancel helper needs an appropriate supported interface.
- Repair the GPIO consumer handoff in both Pi 5 and Pi 3/4 loops before benchmarking. Keep a BCM slot reserved for its entire read lifetime, or copy into scanner-owned storage before releasing it. Never acquire twice at the same tail or continue reading a committed/released slot. Swap content at a defined safe scan boundary; add a pin-free model proving slots cannot be overwritten while scanned.
- Validate scene/mesh growth and distinguish initial active scene count from reserved capacity. Protect `uint16_t` capacity doubling and light/object ID counters from overflow.

### 4.3 Make context and mutations explicit

Prefer explicit-display/explicit-scene native entry points for the new runtime. The legacy TLS API can remain as a compatibility facade. If a phased bridge uses TLS, bind both contexts on the actual executing thread, restore/clear them on exit, and reject wrong-thread transactions.

Do not allow Python setters to race a native render loop. Apply updates at frame boundaries through a bounded native control queue or immutable state snapshots. Finalize shared mapping configuration before workers start; the current shader path changes `scene->image_mapper` after mapper startup. The control path must remain separate from the GPIO hot loop; metrics and synchronization must not add a mutex per pixel or scan clock.

Normalize video output into the same explicitly described frame format/producer contract as CPU/GPU rendering, or isolate it behind an equally safe single-producer implementation. Do not share mutable global stride/cache state between a video worker and the mapper. Define EOF/completion versus looping, flush delayed decoder frames, and use presentation timestamps for native video pacing. A worker exiting on decode/render error must notify the runtime and unblock waiters rather than leaving an apparently running display.

## 5. Python API and resource contract

Replace public raw capsules with extension types, using the existing `hub75gpu` import name unless the user prefers another name:

- `DisplayConfig`, `Display`, `Frame`, `Image`, and reusable `DrawList`.
- `Camera`, `Transform`, `Mesh`, `Scene3D`, and ID-based light/instance handles.
- `Font`, `Text`, and native playback/content controllers as those phases land.
- Typed enums for modes, panel ordering, mapping, gradients, and tone mapping.

Keep Python classes thin; native handles carry the actual resources. Provide context managers and idempotent `close()`. Methods on closed resources raise a consistent exception.

### Ownership rules

- `Display` owns runtime threads/queues and native content references until they stop.
- `Frame` retains its display and records its producer thread and acquisition state. It submits once on successful context exit and cancels on exceptional exit. Nested/reused frames are rejected.
- `Scene3D` retains every mesh/transform added; text retains its font; draw lists retain referenced images/text/scenes. Releasing a local Python variable must not invalidate native rendering.
- Borrowed children retain an owner and use stable IDs/generations where arrays can move. In particular, do not expose a long-lived raw light pointer into an array that can be `realloc()`'d.
- Define explicit-close behavior with dependents: defer native destruction while retained, or reject unsafe closure. Never free a mesh/font still referenced by playback just because its wrapper was explicitly closed.
- Native workers operate on C data only. They must not invoke Python, decrement Python references, or run Python finalizers.
- Use per-module state and GC-aware types rather than new mutable module globals. Explicitly reject unsupported subinterpreter/free-threaded use; per-module state alone does not make the underlying C runtime safe.
- Provide best-effort finalization as a fallback, but document explicit/context-managed shutdown. Avoid requiring Python callbacks or GIL acquisition on workers during interpreter teardown.

### Validation and errors

Validate widths/heights/strides, topology, supported bit-depth alignment, color ranges, finite floats, primitive complexity, mesh indices/counts, and native integer limits before conversion. Do not silently truncate Python integers to `uint16_t`/`uint8_t`. Reuse native config validation as the authority so C and Python accept the same configurations.

Translate native status codes and ID failure sentinels such as `UINT16_MAX` into meaningful exceptions. Expose asynchronous render/decoder errors through controller status and `wait()`/other synchronization calls; worker failure must not just print a message and appear successful.

## 6. Performance design

### 6.1 Coarse operations and retained execution

- Expose complete C operations: image upload/blit, compositing/transforms, polygon/gradient fills, batched lines/points, text rendering, mesh upload, transform batches, and whole-scene render.
- Add reusable C-owned draw lists: marshal and validate once, retain resources, then execute/replay in C. Do not rebuild thousands of Python tuples every frame.
- Native text scrolling, simple transform tracks, and shader time progression use a monotonic native clock. Start with a small set of useful native animation parameters, not a general Python expression/callback engine.
- Cache SDF text rasterization/layout until text/style changes when appropriate. Keep scrolling/compositing in C. Respect the distinction between allocated text image dimensions and post-render text bounds, and regression-test overlays at high render rates.
- Keep `pixel()` and individual primitive calls as convenience/debugging APIs, clearly labeling bulk alternatives.

### 6.2 Buffer protocol: bulk without unsafe zero-copy promises

Use PEP 3118 buffers so `bytes`, `bytearray`, `memoryview`, and compatible NumPy arrays can supply images/mesh arrays without per-element Python calls.

- Preferred image format: RGBA8. Define shape, byte order, row pitch, alpha semantics, and accepted layouts precisely. RGB24 may be supported through an explicit C conversion path.
- Validate byte length, dimensions, dtype/item size, contiguity, strides, overflow, and mesh index validity. Initially reject negative/broadcast/arbitrary strided layouts unless a documented C packing path handles them.
- Start with synchronous native upload/copy into an acquired native slot. Once the call returns, the caller may reuse its input. Never asynchronously retain a raw input pointer after releasing its `Py_buffer`.
- Provide C-owned `Image` storage exporting the buffer protocol for persistent memoryview/NumPy access. Keep allocations alive until all exported buffers are released; reject incompatible resize/close. Define exclusive mutation rules during native use.
- **Do not export writable mapper-ring memory in v1.** A memoryview or NumPy slice cannot reliably be revoked after submission, so a naive zero-copy frame view would permit use-after-free or writes racing display consumption.
- Prefer one measured, bounded native copy to an unsafe zero-copy interface. A future ring-lease exporter requires a complete export-count/pinning/backpressure design and dedicated tests before release.

### 6.3 GIL and concurrency

Release the GIL around substantial drawing/compositing/scene work, uploads where lifetime/exclusive-access rules permit, initialization, decoder/GL operations, queue waits, and joins. Keep very small setters under the GIL if releasing it costs more than the operation.

Acquire Python arguments/strong references/buffers first; then use only native data while the GIL is released; reacquire it before touching Python objects, releasing buffers, or raising exceptions. Design operation guards/lock ordering so concurrent `close()` cannot free an in-flight call and no native mutex held during GIL reacquisition can deadlock another Python caller. A Python exporter being retained prevents deallocation, not concurrent mutation; document and enforce supported mutation behavior.

### 6.4 Backpressure and observability

Keep queues bounded. Define block-with-deadline, nonblocking rejection, and explicit drop-incoming policies; report timeouts/drops rather than silently pretending to submit. Do not implement latest-frame dropping by violating SPSC ownership. Queue depth is a latency/memory tradeoff and should be benchmarked, not simply increased.

Expose native counters/timestamps for frames submitted/rendered/mapped, dropped frames, queue waits/occupancy, and stage durations. Distinguish content FPS, submission-to-consumption latency, and physical panel refresh rate; the existing GPIO refresh counter increments within the PWM loop, so it must not be interpreted as a full-content-frame counter. Collect coarse statistics off the GPIO hot loop; do not log every frame by default.

## 7. Proposed user experience

These examples describe the target interface; they are not currently executable.

```python
import hub75gpu as h

config = h.DisplayConfig(
    width=128, height=128,
    panel_width=64, panel_height=64,
    ports=2, chains=2, bit_depth=48, fps=120,
)

# C owns shader rendering, pacing, mapper, and GPIO output.
with h.Display(config) as display:
    playback = display.play_shader("shaders/cartoon.glsl", time_scale=0.5)
    playback.wait()  # interruptible; KeyboardInterrupt still works
```

```python
# Manual CPU drawing: a few native calls, not Python per-pixel iteration.
with h.Display(config) as display:
    with display.frame(timeout=0.1) as frame:
        frame.clear((0, 0, 0, 255))
        frame.blit(rgba_buffer, width=128, height=128)
        frame.draw(draw_list)  # reusable, C-owned batch
```

Also provide an offscreen backend using the same rendering/binding logic with no GPIO access. It is important for unit tests, image comparisons, and development away from a Raspberry Pi; it is not a simulator that claims to validate electrical timing.

## 8. Packaging and compatibility

- Add `python/pyproject.toml` with a supported PEP 517 build path using setuptools; remove the obsolete `distutils` fallback. Keep root `make` responsible for the shared C library rather than embedding a separate renderer in the extension.
- Package a small `hub75gpu/` layer, `_native` extension, type stubs and `py.typed`, examples, and installation guidance. Do not require large assets unless examples explicitly use them; verify redistribution licenses before bundling fonts/shaders.
- Support explicit CPU/GPU build selection. Recommended initial behavior: CPU-only build by default, GPU+FFmpeg opt-in, one selected native backend per installed extension. Report the selected backend and capabilities; GPU methods on CPU builds raise a clear unsupported-feature exception. Avoid simultaneously loading both same-symbol libraries or silently switching implementations.
- Provide a supported private-library install layout, e.g. `hub75gpu/.libs/`, with package-relative Linux RUNPATH. Also permit an explicitly configured system-library development/deployment mode. Neither mode may depend on a source checkout or ambient `LD_LIBRARY_PATH`.
- Add native build metadata/capability exports and robust compatibility checking. Because `hub75_api()` returns a function-table struct by value, a table-size mismatch cannot safely be discovered only after calling it. Check ABI/build compatibility through a stable exported function first; consider a size/version-negotiated pointer-based API for new consumers.
- Generate/install native pkg-config metadata and keep native headers/library versions matched. Preserve the old API table layout where possible; use additive standalone entry points until a deliberate ABI version change is required.
- Reuse native optimization/NEON flags without blindly applying device-specific `-march=native` flags to portable wheels. Separate strict validation code from `-ffast-math` assumptions so NaN/Inf checks remain reliable.
- Proposed initial target: regular GIL-enabled CPython 3.10+ on Linux/aarch64 Raspberry Pi OS, with pin-free tests on supported desktop Linux. Confirm the minimum Python/OS version and armv7 Pi 3/4 requirements before finalizing CI/wheel scope.
- Begin with reproducible source installs and clean-venv wheel installation tests on target hardware. Publish platform wheels only after dependency, architecture, driver/FFmpeg compatibility, and licensing checks. Do not claim generic manylinux portability for device-specific GPU dependencies without verification.
- Preserve the `import hub75gpu` name. Keep a deprecated procedural facade only if existing Python users need it; it must delegate to the supported runtime, not preserve the prototype's unsafe behavior.

## 9. Phased implementation and exit gates

| Phase | Work and likely files | Exit gate |
| --- | --- | --- |
| 0 — Inventory and baseline | Audit every prototype wrapper against `include/hub75gpu.h`; record resource ownership and fatal paths. Define supported targets/features and create equivalent native benchmark workloads. Add dedicated test targets instead of relying on placeholder `make test`. | Reviewed API/ownership matrix and reproducible C baseline; explicit CPU/GPU and hardware test separation. |
| 1 — Safe C runtime | Add proposed `include/hub75_runtime.h`, `src/runtime.c`, and internal runtime state. Refactor `src/rpihub75.c`, `src/util.c`, `src/lowlevel.c`, `src/pixels.c`, `src/api.c`, and `src/spsc.c` for recoverable startup, tracked threads, stop/wait/destruction, cache ownership, and frame cancellation. Adapt `example.c` to exercise the same lifecycle. | Native offscreen tests cover partial failures, full queues, cancellation, sequential differently configured sessions, and leak-free teardown; C example remains build-compatible. |
| 2 — Core Python vertical slice | Replace capsule globals with `_native` module state/types; add config, display lifecycle, frame context, errors, image upload and basic native drawing. Add CPU source-install packaging and offscreen integration tests. | A clean venv can install/import; one hardware-free frame and one opt-in hardware frame succeed; exceptions/KeyboardInterrupt close safely; GIL concurrency test passes. |
| 3 — Performance APIs | Add C bulk image/draw/transform operations, reusable draw lists, buffer-protocol storage, whole-scene rendering, and statistics. Add mesh/camera/material/light wrappers with safe references. | Native/Python output parity; no unsafe ring views; batching shows measured benefit; no steady-state Python per-pixel processing. |
| 4 — Autonomous content | Expose recoverable GPU/video playback and SDF text/layer control; reconcile video queue/format ownership. Add C retained render loop and focused native animation tracks; serialize live updates at frame boundaries. | Shader/video/text/scene content continues with Python idle; malformed shaders/files never exit the process; mode changes and stop under load pass tests. |
| 5 — Release hardening | Finish GPU packaging, ABI/capability checks, type hints, docs/migration, clean-wheel tests, Pi validation, profiling, and soak tests. | Agreed performance/reliability gates pass on supported targets; CPU package imports without GPU dependencies; documented install/run/close paths are reproducible. |

Phases 3 and 4 can proceed in parallel after the core lifecycle and frame contract stabilize. Native safety and correct teardown are prerequisites, not cleanup work to postpone until after the Python API ships. A source-installed CPU preview may ship after phase 2, but should not be labeled feature-complete production support.

### Proposed project layout

```text
include/hub75_runtime.h       # additive lifecycle/bulk/capability contract
src/runtime.c                # native runtime and producer-mode coordination
src/render_commands.c        # proposed reusable native draw-list execution
python/pyproject.toml
python/setup.py               # extension/native build integration only
python/hub75gpu/__init__.py
python/hub75gpu/_native.c     # split into focused C binding files as needed
python/hub75gpu/__init__.pyi
python/hub75gpu/py.typed
python/tests/
python/examples/
python/benchmarks/
```

The exact split can change; avoid a large Python-specific native implementation that duplicates shared C functionality.

## 10. Validation and performance gates

### Hardware-free automated checks

- Native unit tests: config boundaries, checked allocation sizes, start/stop states, failure injection at each startup stage, queue reservation/submit/cancel balance, GPIO held-frame ownership under producer reuse, stop before first frame, blocked stop, and cleanup of all tracked resources.
- Binding tests: wrong types/ranges, oversized integers, invalid enums/indices, nonfinite floats, closed handles, borrowed-child lifetimes, garbage collection, retained resources, cross-thread misuse, and wrong mode/frame nesting.
- Buffer tests: RGB/RGBA channel order and alpha, padded rows if supported, wrong lengths/shapes/dtypes, rejected negative/broadcast strides, exported-buffer close/resize, input reuse after synchronous upload, and exceptions during frames.
- Concurrency tests: unrelated Python threads make progress during long native work/waits; simultaneous close/mutation does not deadlock or race; multiple manual producers are rejected.
- Pixel/scene/text image comparisons against native C reference workloads. Include composited colors, text wrapping bounds, and stale-cache regressions across differently sized sessions.
- Subprocess tests: invalid config/shaders/media and interrupted initialization produce exceptions/clean exit, not interpreter termination or hangs. Headless GPU checks are capability-gated and separate from GPIO tests.
- Packaging: build/install sdist and wheel into fresh venvs, run outside the checkout, verify loader paths and incompatible-native-library rejection, and test CPU import on a system without GPU/FFmpeg libraries.
- Run native sanitizers/leak checks on supported pin-free builds; add targeted race checks where tooling permits. Give hardware tests explicit opt-in markers and timeouts; never automatically activate GPIO in normal CI.

### Pi hardware validation

On an agreed panel/HAT configuration, compare the same native and Python-driven workloads: full-frame upload, dense drawing batches, filled/shadowed 3D, scrolling SDF over a shader, shader-only playback, and local video. Use identical compiler flags, dimensions, bit depth, target FPS, affinity, and queue settings. Measure after warm-up over repeated runs.

Record content FPS, CPU per thread/core, p50/p95/p99 render and submission latency, queue waits/drops, memory use, shutdown latency, and panel refresh stability under CPU/I/O load. Use a scope/logic analyzer where electrical timing or tearing claims require one. No binding design can guarantee a particular panel refresh rate across arbitrary hardware/settings.

Proposed gates to confirm after baseline collection:

- Autonomous Python-controlled shader/video/retained workloads have **no per-frame Python invocation** and no more than **5% throughput regression** relative to the equivalent direct-C workload.
- Batched manual drawing/scene submission is within **10% of equivalent direct C** for substantive representative workloads; report absolute overhead for tiny workloads where percentages are misleading.
- No new frame-drop/refresh-jitter regression at matched queue depth/load. A fast enqueue returning early is not proof of faster display output.
- Eight-hour mixed-workload soak with stable bounded memory, no monotonic descriptor/thread growth, and no deadlocks. Repeated create/start/close cycles pass leak checks, including after injected failures.
- Stop/close normally completes within an agreed bound; test stop while queues are full, initialization fails, or media is being read. Timeouts report a still-valid stopping session instead of freeing live workers.

These are proposed acceptance targets, not measured results or a promise that all existing C workloads already achieve them.

## 11. Questions and working assumptions

The plan can proceed with these defaults, but the following should be answered before API/package scope is frozen:

1. **Which workflows should be prioritized:** shader/video playback, scrolling text, CPU image/canvas drawing, or 3D scenes? Default: safe CPU/image vertical slice first, autonomous shader/video/text next, with 3D bulk bindings following the core resource model.
2. **Which deployment targets matter:** Pi 5/aarch64 only initially, or Pi 3/4 and 32-bit Raspberry Pi OS too? What minimum Python version and OS release are required? Default: Pi 5/aarch64, regular CPython 3.10+, Linux, with other platforms explicitly tested before support is claimed.
3. **Is backward compatibility with the capsule/procedural Python prototype required?** Default: preserve the import name, introduce a typed API, and add old function aliases only where useful and safe.
4. **Should GPU+FFmpeg be the default installation profile?** Default: minimal CPU install plus explicit GPU build selection; NumPy/Pillow remain optional integrations.
5. **What panel configurations and latency/FPS goals define success?** Default: benchmark representative 64x64 and 128x128 configurations with the project's existing native paths, then agree on absolute budgets alongside the relative gates above.

### Planning validation limits

Source inspection is sufficient to identify the API mismatches above. A local syntax-check attempt could not validate the binding because this environment lacks `python3-config` and the Python development header `Python.h`. No build success, benchmark result, GPIO activation, or hardware correctness is claimed by this planning task.
