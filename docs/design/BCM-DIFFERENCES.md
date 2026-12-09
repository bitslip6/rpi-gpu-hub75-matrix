# Weighted BCM: confirmed differences and display-path optimization options

## Scope and evidence

This compares the current weighted implementation in `rpi-gpu-hub75-matrix`
with the local `/home/cory/rpi-rgb-led-matrix` checkout, whose HEAD is
`14464b3ad8974665f75a3c82355cf872311fec21`.

The primary comparison is its **Pi 5 RP1 RIO backend**, not its PIO backend or
its traditional BCM GPIO/hardware-PWM backend. These are different output paths.

Primary sources:

- Ours: `src/weighted_bcm.c`, `src/weighted_rio.c`, `include/weighted_rio.h`,
  `src/runtime.c`, `src/rpihub75.c`, and `src/spsc.c`.
- Reference: `lib/rp1/rp1_rio_backend.cc`, `lib/framebuffer.cc`,
  `lib/framebuffer-internal.h`, `lib/led-matrix.cc`, and `lib/gpio.cc`.

Sections 1–3 describe confirmed source behavior. Section 4 contains **proposals,
not implemented changes or demonstrated performance improvements**. No hardware
benchmark or electrical timing measurement is implied by this comparison.

**Integration status (updated after phase 4):** weighted encoding, mode-sized
queues and the basic Pi 5 scanner are connected in the runtime and legacy paths.
The sink selects the encoder once at startup. Physical weighted queues require
at least two slots and unsupported hardware is rejected at startup. The existing
compact plane-major queue plus private row-major staging representation is
retained; the copy-reduction alternatives in section 4 are still proposals, not
implemented changes. The motion investigation later measured about 82.3 active cycles/s before
shift/exposure overlap. The shared scanner now implements bounded-burst overlap;
see `tests/README-weighted-overlap.md`. The first user report is noticeably
better motion with about 91.3 active cycles/s from runtime counters (not an
electrical timing measurement).

## 1. Confirmed implementation differences

| Area | Our weighted implementation | Local reference Pi 5 RIO implementation |
| --- | --- | --- |
| PWM scan order | Every plane of one row before advancing to the next row | Same basic row-then-plane order; also supports interlaced row order |
| Binary precision | 1–11 selected PWM planes | Fixed 11-plane framebuffer representation, with selected planes emitted |
| Encoded storage | Compact `[plane][scanned row][x]` data-only words | Framebuffer already uses `[scanned row][plane][x]` |
| Scan storage | Separate aligned `[row][plane][x]` prepared buffer | Reads framebuffer words directly |
| Pixel output | Two full RIO Out stores per pixel; illuminated bursts mask next data and retain the current address/OE | Also two full Out stores per pixel, with setup delays and overlap accounting |
| Pixel-loop work | Eight-word preload, prefetch, stores and CLK OR; illuminated bursts also mask/prefix data; timing/stop checks only between bursts | Column loop accounts for remaining exposure and applies configured setup delays |
| Exposure | One counter-based deadline after latching, shared by overlap and remaining wait | Exposure budget expressed in nominal pixel periods, consumed during shifting, then a remaining-duration busy wait |
| Overlap | Next-plane shifting in bounded fixed-eight-pixel bursts; short/expired exposures finish before remaining blank shifting; final exposure drains before return | Shifts next plane during previous plane's exposure; preserves pending exposure across refresh calls |
| Pixel clock adjustment | No selectable pixel setup/slowdown kernel yet | `gpio_slowdown` controls setup delays |
| Alignment/cache preparation | Explicit 64-byte staging alignment, initialization page touch, software prefetch and register preload | Direct contiguous framebuffer scan; no equivalent explicit alignment/prefetch in this backend |
| Row addressing | Existing compile-time pin mapping and row-address helper | Several hardware mappings and row-address protocols |
| Panel initialization | No new weighted-specific panel initialization added | RIO backend implements FM6126/FM6127 initialization |
| Mutable state | Per-scanner context and caller-owned LUT/frame data | RIO state is held in a global backend object |
| Frame handoff | Existing held SPSC reservation; wrapper prepares only on replacement | FrameCanvas/VSync handoff; RIO carries pending exposure into the next refresh |

The reference's source-level overlap checks may compile into branches or
conditional instructions. The table does not assert a particular compiled
instruction sequence for that library.

### Exposure overlap versus a smaller pixel loop

Our earlier non-overlapped path approximately paid:

```text
cycle time ≈ sum(shift time + exposure time + control overhead)
```

A correctly pipelined path approximately pays:

```text
cycle time ≈ sum(max(next shift time, previous exposure time) + control overhead)
```

These are conceptual steady-state models, not measured timings. Startup, final
exposure handling, row changes and scheduling add complications.

Both paths now overlap shifting and exposure, with different timing machinery.
Our conservative burst-admission margin, between-burst barriers/counter reads,
short-plane fallback and full-frame drain reduce achievable savings relative to
the idealized formula. Only a new hardware run can establish a refresh gain.

For example, 11 planes, a requested 130 ns LSB and 32 scanned rows require
`32 × 130 ns × 2047 = 8.51552 ms` of requested exposure alone. Without overlap,
shifting and control overhead add to that, giving an exposure-only ceiling of
about 117 Hz. This remains an exposure-only ceiling for unchanged settings,
not a measured or promised post-overlap refresh rate.

### Timing source and clock setup

Our `h75_weighted_rio_ticks()` rounds each requested exposure up to counter ticks;
on AArch64, the scanner reads `cntfrq_el0` and waits using `cntvct_el0`. Device
completion barriers are at control boundaries, not inside the pixel burst.
Linux preemption and MMIO/control overhead can still lengthen actual exposure.

The reference converts durations into active-word counts using a nominal pixel
clock of `20 MHz / gpio_slowdown`. It decrements that count while shifting and
busy-waits for any remainder. Its `BusyWaitNanos()` uses a fixed eight-NOP delay
for requests at or below 250 ns, rather than timing those requests against a
counter. Consequently, actual shift throughput and setup-delay behavior matter
to the resulting exposure.

Conversely, its explicit clock setup delays provide a compatibility control we
do not yet have. Back-to-back stores are less CPU work, but not proof that every
panel/cable combination has adequate data setup and clock pulse width.

The reference's traditional non-RIO backend can use hardware PWM for OE. That
hardware pulse mechanism must not be attributed to its Pi 5 RIO implementation.

### Color and reduced-bit-depth semantics

- Both implementations can map bytes directly into an approximately CIE-corrected
  11-bit value without a gamma-corrected 8-bit intermediate.
- Our CIE calculation uses the exact linear-branch constant `24389/27`; the
  reference uses `902.3`. They are not identical calculations.
- Our brightness is linear drive scaling **after** the curve, in `0..254`.
  The reference's CIE path applies its `1..100` brightness setting **before** the
  nonlinear curve. Normalized half brightness at full-white input is about
  `1024/2047` in ours versus `377/2047` in the reference. Matching numeric
  brightness percentages is not an equal-drive comparison.
- Ours supports CIE or configurable GAMMA. The reference's alternate direct-map
  path scales an 8-bit value and shifts it into the 11-bit representation; it is
  not equivalent to our final-precision GAMMA LUT.
- Our reduced precision uses `pwm_bits` planes starting at `pwm_lsb_ns`. The
  reference skips lower planes of its fixed 11-plane representation, retaining
  their original higher-plane durations. Lowering the bit count therefore has
  different exposure/refresh consequences.

### Row-address policy correction

Both weighted entry points now use `h75_weighted_row_to_address()` from
`src/row_address.c`, defaulting to direct addressing (offset 0). Equal-slot keeps
`row_to_address()` with its historical -1 offset and address arithmetic: it
exposes previously latched data during the next shift, whereas weighted output
latches a row before exposing it. Reusing the legacy compensation in weighted
mode selected the preceding address, wrapping row 0 to address 31 on 64-row panels.

This correction follows a user report of misplaced first-row content near the
32-row boundary in weighted mode only. Hardware-free tests cover the production
address policy and RGB-to-GPIO row delivery, including three chains/three ports;
**the user subsequently confirmed the row-address correction works well**.

Both helpers preserve `ADDRESS_LSB_IS_A`. Explicit `ROW_ADDRESS_Y_OFFSET` builds
apply to both modes unless `WEIGHTED_ROW_ADDRESS_Y_OFFSET` overrides weighted
output. The reference's normal direct addressing likewise uses no compensation.

## 2. Special note: our additional BCM staging copy

### What happens now in the weighted helpers

```text
preprocessed RGB/RGBA
    │ h75_weighted_encode()
    ▼
compact GPIO data words: [plane][row][x]
    │ h75_weighted_rio_prepare() — only for a new held frame
    │ reads every encoded word, transposes row/plane order,
    │ validates data bits and ORs the row/control prefix
    ▼
private scan-ready words: [row][plane][x]
    │ h75_weighted_rio_cycle() — may repeat many times
    ▼
RIO Out writes
```

The extra step is **not just a `memcpy`**: it changes layout and prepares GPIO
words. Nevertheless, it is an additional complete read/write pass and another
frame-sized allocation. It runs on the GPIO consumer while blank, so it also
adds a frame-replacement service gap before the new cycle starts.

Repeating a held frame does not call prepare again. Published frames bypassed
before adoption are not individually staged by this wrapper.

The reference avoids this particular pass because its framebuffer is already
laid out in scan order. `Framebuffer::SetPixel()` writes GPIO plane data into
that representation; `Rp1RioDumpFramebuffer()` reads it directly. This does not
mean its entire application has no copies: it also has explicit framebuffer
copy/deserialization operations, and application-side preparation varies.

### Size and traffic accounting

Let:

```text
W = shifted width, including horizontal chains
R = scanned rows = panel_height / 2
B = selected PWM bits
S = W × R × B × sizeof(uint32_t)
```

Our compact frame occupies `S` bytes. The private scanner allocation occupies
another `S + 128` bytes; the last 128 bytes are prefetch padding. This excludes
scanner descriptors, queue metadata, raw images, LUTs and other allocations.

With `N` compact queue slots, the weighted queue plus current scanner staging
requires approximately `(N + 1) × S + 128` bytes, excluding metadata. Phase 4
now allocates these mode-sized slots; this remains memory accounting, not a
measured cache/DRAM bandwidth result.

| W | R | B | Compact frame S | Extra staging allocation | Logical extra reads + writes per adopted frame |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 32 | 11 | 88 KiB | 88 KiB + 128 B | 176 KiB |
| 192 | 32 | 11 | 264 KiB | 264 KiB + 128 B | 528 KiB |
| 4096 | 32 | 11 | 5.5 MiB | 5.5 MiB + 128 B | 11 MiB |

At 60 adopted frames/s, the 64-wide example adds about **10.31 MiB/s** of logical
CPU read/write traffic for this pass. Actual DRAM traffic depends on cache
residency, write allocation, writeback and producer/consumer cache coherence;
these numbers are not a memory-bus benchmark.

Parallel ports share words, so increasing ports alone does not multiply `S`.
It does increase raw image size and RGB-to-plane conversion work.

### Why the copy exists, and why to reconsider it

Benefits:

- Preserves the phase-2 encoder's documented compact plane-major contract.
- Gives the scanner one sequential, explicitly aligned memory stream.
- Moves address/OE packing and validation outside the GPIO pixel loop.
- Keeps repeated scans independent of encoder/image/LUT accesses.

Costs:

- Extra full-frame storage and CPU memory traffic.
- Extra work on the time-sensitive GPIO consumer at frame replacement.
- Additional cache pressure and cross-core transfer of the compact input before
  the scanner rewrites it into its own buffer.

Cache warming is not a sufficient reason to retain the pass automatically: a
buffer written directly by the producer can also be scanned with prefetching.
Neither method guarantees cache residency under Linux or for large chains.

**Moving the transpose into the mapper without fusing it with conversion moves
work off the GPIO thread, but does not eliminate the additional memory pass.**

### Other existing image copies: separate concerns

The current runtime also has these independently identifiable operations:

- A frame lease points rendering directly into an acquired RGBA queue slot;
  that acquisition is not itself a full-image copy.
- Uploading external pixels can copy/convert them into that slot.
- `sink_main()` copies consumed RGBA data into `r->latest` for snapshot/readback,
  before calling the selected legacy or weighted mapper.
- An explicit snapshot request copies `latest` into caller-provided storage.
- Legacy image mapping and per-panel preprocessing can use intermediate image
  buffers when those features are enabled. The standalone weighted encoder
  expects already-preprocessed input and does not invoke those passes itself.

These costs must not be attributed to BCM staging or presumed mandatory for
all drawing/upload paths. Removing the `latest` copy requires a deliberate
snapshot/lifetime policy; it is not part of eliminating the BCM transpose.

## 3. Confirmed characteristics of our current RGB-to-plane conversion

`h75_weighted_encode()` currently:

1. Validates geometry, capacities and all 768 LUT entries on every call.
2. Traverses scanned row and x, then active ports, upper/lower halves and wires.
3. Loads a final-precision PWM value from the logical channel LUT for each input
   channel; curve calculations are already outside per-frame pixel conversion.
4. Tests every selected PWM bit and ORs the corresponding GPIO mask into a
   local `packed[11]` array.
5. Stores that pixel's plane words to plane-major destinations.

The final destination addresses for one x are separated by `R × W` words.
As x advances, each plane's individual write stream is sequential. Thus the
encoder has up to 11 simultaneous output streams; it is not accurate to call
all of its writes random or assume every write misses cache.

The current kernel is a correctness-oriented generic implementation. It has
runtime topology/permutation work and source-level conditional bit packing.
The compiler may hoist calculations or if-convert branches; source structure
alone is not a measured CPU cost.

## 4. Potential conversion/display optimizations — not implemented

### A. Fuse conversion with scan-order output: highest-priority copy reduction

Add an internal encoder variant that writes `[row][plane][x]` directly into a
reserved weighted output slot. Retain the existing plane-major encoder as the
reference/test API unless intentionally revising its documented contract.

Two choices:

1. **Data-only row-major slots.** The GPIO kernel applies a constant cached
   row/control prefix. This removes the staging allocation/pass but introduces
   another OR per pixel compared with today's fully prefixed staging words.
   It remains branchless and needs no per-pixel lookup.
2. **Fully prepared row-major slots.** Conversion ORs precomputed row/control
   prefixes into the emitted words, allowing essentially today's burst to read
   the reserved queue slot directly. This removes the extra pass and preserves
   minimal pixel work, but couples encoded payloads to the scanner configuration.

For the fully prepared option, publish an immutable scan configuration to the
mapper at startup. Do not read MMIO per pixel or require the producer to discover
register state. The preserved non-HUB75 output snapshot and the policy for any
other GPIO users need explicit ownership rules.

In either option:

- Keep existing SPSC acquire/commit and held-frame ownership; no queue redesign.
- Complete a slot before publication; never mutate a held frame.
- Exchange frames only at complete weighted-cycle boundaries.
- Ensure actual queue payload addresses and slot strides meet alignment needs.
  **Current `spsc_create()` uses `malloc()` and places data after its header; it
  does not explicitly guarantee 64-byte payload alignment.** Removing staging
  must not silently remove the alignment guarantee on which a fast kernel relies.
- Validate mode-specific sizes and representation before scanning. Do not send
  fully prefixed words through the existing data-only validation unchanged.

This would revise the weighted storage choice in `BCM_PLAN.md`. Make that change
explicit rather than silently changing the existing plane-major API.

**Overlap constraint:** prepared words still contain OE=blank. The current
illuminated burst masks out their control/address bits and applies the CURRENT
address with OE active, while blank shifting uses the unchanged minimal kernel.
Any future representation change must retain this distinction. No duplicated
clock-high/low or illuminated/blank frame buffers were added.

### B. Tile RGB-to-plane conversion for cache-local output

Evaluate a small x tile, for example 16 pixels:

```text
for each scanned row:
    for each 16-pixel tile:
        load upper/lower RGB values for each active port
        perform each channel's PWM LUT lookup once
        assemble plane words for this tile
        store each plane's contiguous 16-word span to its final scan-order slot
```

A packed `11 × 16 × uint32_t` tile is only 704 bytes. Even with temporary PWM
values for three ports and both halves, the working set can remain small.
The goal is short, contiguous output spans and source reuse, not allocation of
another full-frame PWM or intermediate corrected-byte image.

Simply changing the destination formula to row-major still leaves up to 11
write streams per x. Tiling is a separate opportunity. Conversely, looping over
planes first and rereading the complete RGB image/LUTs for every plane could
trade the removed transpose for substantial repeated work; do not assume it wins.

### C. Resolve topology, wire order and row pointers before the hot conversion loop

Build an immutable encoder plan containing:

- Active port count and upper/lower source-row offsets.
- Resolved logical-channel offsets and LUT pointers for each physical wire.
- GPIO masks or small port-packing tables.
- Plane count, output strides and optional row/control prefixes.

Consider specialized 1-, 2- and 3-port kernels selected once, plus a fast 11-bit
case if useful. Keep less-common configurations on the generic reference path.
Do not put a new function-pointer call or topology switch inside each pixel.
Avoid generating so many variants that instruction-cache pressure becomes the
next problem.

### D. Evaluate branchless or small-LUT plane packing

Possible alternatives to each source-level `if (value & plane_mask)`:

```c
packed[plane] |= (0u - ((value >> plane) & 1u)) & gpio_mask;
```

Or gather each port's six upper/lower RGB bits into a 6-bit index and use a
64-entry GPIO-word table for that port. Three such uint32 tables occupy only
768 bytes. Resolve wire order when constructing the plan/table.

Do not assume replacing branches makes conversion faster: the compiler may
already if-convert, and extra shifts, masks or table accesses can cost more.
Inspect generated code and compare complete conversion throughput.

Avoid casually expanding LUTs into every pin × input byte × plane combination:
18 lanes × 256 bytes × 11 planes × 4 bytes is **198 KiB**, versus the current
1.5 KiB PWM LUT. That removes some arithmetic but can materially worsen cache
locality and compete with scan data.

### E. Fold optional preprocessing only where semantics allow

For supported mappings, an immutable source-coordinate/row plan could avoid a
whole-image remap buffer. Repeated panel-specific calibration might be folded
into final-precision per-panel/channel LUTs instead of another byte-image pass.

However, arbitrary mapper callbacks may require a fallback buffer. Moving
scale/offset operations across the color curve or eliminating an intermediate
rounding step changes results. Preserve existing behavior where required, and
document/test any intentional high-precision weighted-mode differences. Never
reintroduce a gamma-corrected 8-bit intermediate just to simplify fusion.

A private validated immutable LUT/encoder plan could also avoid rescanning 768
LUT entries every frame. The existing public, caller-modifiable LUT API should
retain appropriate validation; do not simply remove its checks.

## 5. Recommended next steps and acceptance checks

1. Phase 4 retains the documented two-stage representation. As follow-up work,
   compare direct row-major data-only and fully prepared slots against this
   now-connected baseline before changing the output representation.
2. Preserve SPSC/held-frame ownership and implement alignment without redesigning
   the queue. Keep the legacy encoder/output unchanged.
3. Use existing reconstruction/layout tests to prove equivalence across all
   PWM bits, color orders, rows, ports and chain offsets. For prefixed words,
   compare decoded data bits separately from control/address bits.
4. Compare CPU conversion time, frame-adoption preparation time, allocation size
   and complete-cycle time. Distinguish submitted, adopted and repeated frames.
   Do not report logical copy traffic as measured DRAM bandwidth.
5. Verify row-address offset and pixel setup reliability on the display. If a
   slower GPIO kernel is needed, select it outside the inner loop.
6. Evaluate the implemented elapsed-time-based, bounded-burst overlap on the
   display. Counter timing, not a nominal-word exposure budget, controls OE.
   Keep electrical timing and visible-performance claims separate from the
   hardware-free sequencing tests.

The likely highest-value conversion change is **writing the final scan-order
queue representation during RGB-to-BCM mapping**, rather than converting to
plane-major data and immediately transposing/copying it on the GPIO thread.
This remains a proposal until correctness and whole-path performance are checked.
