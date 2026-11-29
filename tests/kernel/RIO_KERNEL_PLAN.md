# Plan B — kernel-assisted RIO for maximum throughput and determinism

Builds on `../RIO_USERSPACE_PLAN.md`. Preserve its immutable schedules, off-core
preparation, correct buffer ownership, full-cycle definitions and measurements.
Keep userspace RIO as the A/B control. This is a staged engineering plan, not a
claim that interrupt-free 20–25MHz GPIO output has been established.

## 1. Goal and limits

Keep the CPU-to-RP1 posted-write path that reportedly supports 20–25Mpixel/s.
Remove ordinary software interference during emission, place service work at
explicit blanked boundaries, and bound the cost of handing off prepared data.
GPU, video, text, tone mapping, BCM conversion and schedule preparation remain
on CPUs0–2. CPU3 performs emission and minimal boundary bookkeeping only.

A Linux module cannot create a larger PCIe write buffer or eliminate bus
backpressure. It does not automatically make a kthread non-preemptible. Kernel
MMIO accessors can be slower than the current userspace stores; demonstrate
parity before attributing a benefit to privilege level.

Strict goal: local *maskable* interrupt handling on CPU3 only outside protected
emit epochs, ideally once per full scan cycle at 200–1000 cycles/s where feasible.
This does not mean all system interrupts execute only once/frame: CPUs0–2 keep
servicing devices continuously. NMI-like/firmware exceptions and hardware stalls
remain outside the guarantee, and safe progress may require earlier service.

A full 1–5ms IRQ-off epoch is a major latency trade-off, not a free optimization.
It can delay IPIs or cross-CPU dependencies even when local device IRQs are moved.
Do not ship a whole-frame blackout before evaluating those effects. Do not use
stop_machine, global IRQ masking, CPU-offline hijacking or an unbounded IRQ-off
busy loop as the implementation.

## 2. Reuse the userspace work and establish the timing budget

Reuse Plan A's frame formula and examples. The present full-cycle count is
width * scanned_rows * planes. Many configurations cannot reach 1000 full
cycles/s, and some cannot reach 200 even at 25Mpixel/s. Kernel changes do not
remove those pixel counts. Specify a reduced workload, accept lower full-cycle
rate, or add more safe boundaries; never substitute plane-sweep frequency.

Use:

    P = emit + required protocol/dwell + blanked service + margin
    effective pixel throughput = shifted pixels / P

At a 5% non-emission fraction, 20Mpixel/s peak becomes at most 19Mpixel/s average;
25 becomes 23.75. To average 20 with 5% total overhead requires >21.05Mpixel/s peak.
Keep target average, peak, full-cycle rate and content update rate separate.

## 3. Phase K0 — kernel configuration and observability, no new output module yet

For the same-source Pi 5 desktop cross-compilation and recoverable full-dynticks
configuration experiment, see [FULL_DYNTICKS_CROSS_COMPILE.md](FULL_DYNTICKS_CROSS_COMPILE.md).
It covers K0 only; it does not introduce the output modules or IRQ masking below.

If available kernels cannot supply the userspace isolation features, build a
separate recoverable kernel with supported full dynticks/RCU callback offload.
The archived experimental config lacks NO_HZ_FULL and rejects nohz_full/rcu_nocbs
at boot. Add/verify the appropriate Kconfig options for this exact source tree;
do not rely on scripts/config setting symbols that olddefconfig later removes.

Build normal and PREEMPT_RT variants only if needed for an actual comparison.
Use unique release names, matching module sets and explicit rollback. Preserve
PIO DMA experiments separately; do not mix source-burst changes into RIO tests.

Optional diagnostic configuration includes OSNOISE/TIMERLAT and narrow irq/sched
tracing where supported. Run intrusive tracing in characterization builds/runs;
disable it for final throughput/gap measurements. Enable ordinary lock/RCU error
checks during development rather than hide warnings to make a test look clean.

Expected effect: this can remove avoidable tick/offload noise from the userspace
baseline. No assumed raw RIO speed increase. Full dynticks is principally useful
for userspace execution; do not manually mark a busy kernel loop as RCU-idle or
userspace to suppress its tick. A kthread still needs valid scheduling/RCU progress.

## 4. Phase K1 — minimal bounded RIO scope-test module

Create a new optional experimental module and userspace controller; do not move
the entire graphics library into the kernel. Panels disconnected, explicit
opt-in GPIO output, OE high. Acquire the relevant GPIO/pin resources through a
reviewed driver integration; respect the existing RP1 GPIO provider and pin mux.
Do not independently grab conflicting register resources or overwrite unowned
pins. No simultaneous PIO/RIO applications.

Start with a fixed/prepared test sequence in preallocated ordinary kernel RAM.
The module must have a finite run length and mandatory cleanup; it cannot start
a permanent loop merely by being loaded. No user-memory access, allocation,
printing, sleeping lock, faulting path, or blocking API inside the emit epoch.

For identical stores and data, compare:

1. Pinned kthread, normal interrupt/preemption behavior.
2. Pinned worker with preemption disabled during a short emit epoch.
3. Pinned worker with preemption and local maskable IRQs disabled during that
   same epoch, saving/restoring prior IRQ flags correctly.

Preempt_disable is not IRQ masking; local_bh_disable is not hard-IRQ masking.
PREEMPT_RT spinlock behavior must not be mistaken for either. Do not hold an
unrelated lock while running the sequence.

Use reviewed MMIO mappings/accessors and compiler ordering. Compare relaxed
ordered stores where appropriate, not gratuitous completion barriers per pixel.
Never use normal cached or write-combined mappings that can merge/lose required
GPIO transitions. Check physical data setup/hold and CLK pulse width, not merely
CPU instruction speed. RIO atomic aliases may preserve other pins at two stores
per pixel using prepared transitions; validate state tracking before using them.

Start with row-size epochs: 64/128/256/512 pixels correspond to approximately
3.2/6.4/12.8/25.6us at 20Mpixel/s, plus actual loop/control cost. Calibrate a
validated maximum. The initial development ceiling should be in the tens of
microseconds, not a full 5ms cycle. Check stop/budget between bounded subgroups
if needed; measure the overhead and do not claim a counter check prevents an
arbitrarily stalled MMIO transaction.

At epoch exit, blank/stop CLK as designed, restore IRQs and preemption, and
provide real scheduling/RCU progress outside the critical section. A high-priority
kthread spinning forever between IRQ-off sections is not sufficient.

## 5. Phase K2 — production-like frame handoff with bounded ownership

Control interface: versioned char-device API for configuration, buffers, finite
start/stop and statistics. No arbitrary physical addresses or register writes.
Use a restrictive device permission policy and validated size/pin/timing limits.

Prefer initially copying completed user schedules into a kernel-owned bounded
ring in sleepable control context on CPUs0–2. At 20–25Mpixel/s compact four-byte
schedules are 80–100MB/s; measure whether copies matter before zero-copy complexity.
Later consider mapped shared slots with explicit ownership and validation; pin or
map memory before execution, never invoke user faults from the critical section.
Published schedule/control fields must not mutate while the emitter uses them.

- Prepare FREE/BUILDING/READY/ACTIVE ownership and sequence numbers off-core.
- Check/publish a bounded number of descriptors once per safe boundary.
- Keep the active image until a complete replacement is ready; underrun policy
  is explicit repeat-complete-frame or blank, not partial/stale buffer reuse.
- Keep copy/validation, ioctl work, wakeups and logs off CPU3 where possible.
- Prevent unload/reconfiguration while active; stop must join the worker before
  unmapping GPIO/freeing schedules. Handle process close and CPU hotplug safely.
- If the controller dies, stop at the next safe boundary and blank. A watchdog
  on another CPU can request stop, not guarantee immediate service while IRQs
  are masked or the bus/CPU is stuck. External OE fail-safe is required if that
  failure mode needs an independent safety guarantee.

Avoid per-frame IPI work on the emitter. Prefer cacheline-separated state and
bounded polling at a boundary; allow notifications on housekeeping CPUs.

## 6. Phase K3 — full-cycle IRQ-service policy, only if proven safe

The ideal cycle is:

    prepare on CPUs0–2
    -> CPU3 enters protected emit epoch
    -> complete one full scan cycle
    -> OE high, CLK low, LAT inactive; ensure remote blanking as required
    -> restore IRQs/preemption
    -> real service/blocking window and minimal publication
    -> next cycle

The service window must allow pending interrupts and required local kernel work
real execution time, not just an instantaneous enable/disable pair. An IRQ can
arrive while closing the window and remain pending until the next epoch; ensure
that worst-case deferral is acceptable to every dependency. Use absolute cycle
pacing; overload produces explicit misses/blanking rather than overclocking or
truncating exposure to “catch up.”

Expand the permitted IRQ-off duration only after row-size tests: tens of us,
then larger subcycle epochs, then (optionally) ~1ms/full cycle. Considering up to
5ms at 200Hz is an aggressive appliance-only mode requiring specific system-wide
validation and acceptance of that latency. It must not be the default. If that
mode cannot be made safe, subdivide at blanked row/plane boundaries and state
that the once/full-cycle interrupt goal was not met.

Measure other-CPU IPI/TLB/call-function delays, GPU/storage/network behavior,
RCU progress, timer latencies, thermals and recovery under load. Avoid hiding
stall reports by simply disabling watchdogs/RCU checks. Dedicated emitter address
space and no dynamic mappings help, but cannot eliminate global dependencies.

IRQ affinity, RT priorities and cpusets still apply; these reduce the amount of
work that accumulates at a boundary. A kernel epoch should not need to be
interrupted by a rendering/control task. PREEMPT_RT can help outside the epoch;
inside a physically IRQ-masked region its threading is not the relevant protection.

## 7. Optional core-kernel changes, if evidence justifies them

A normal module with bounded critical sections may be enough. Prefer documented
mechanisms over broad kernel surgery. Only after identifying actual residual
software causes consider:

- Better CPU3 housekeeping exclusion/workqueue and timer placement; avoid
  repeatedly sending avoidable cross-CPU callbacks to the emitter.
- A reviewed core integration for entering/leaving dedicated emit epochs and
  maintaining correct scheduler/RCU accounting if normal kthread behavior adds
  unavoidable boundary overhead. This is substantially riskier than a module;
  do not falsify quiescent states to suppress checks.
- A cooperating RP1 GPIO-driver fast-path that exposes reserved owned-bit MMIO
  access to the emitter without per-pixel gpiolib calls or conflicting ownership.
- Verified PCIe/interconnect QoS or posted-write configuration, only if measured
  bus stalls dominate and hardware documentation supports the changes. Device
  ordering and posted-blank completion must remain correct; ASPM/clock changes
  need independent power/thermal and system-wide testing.

Do NOT prioritize blanket IRQ suppression, removal of all kernel preemption,
turning off global safety mechanisms, or increasing CPU frequency as substitutes
for measuring RIO bus limits. Cross-CPU disruption can exceed the display benefit.

If masked-epoch output still has substantial gaps, classify them as nonordinary
interrupt causes before adding more masking. Kernel software cannot guarantee
nanosecond-period edges through a nondeterministic PCIe path. An independently
clocked output engine remains the architectural option if strict per-edge bounds
are mandatory; RP1-local staging/PIO is separate from maximizing CPU RIO.

## 8. Estimated performance and image improvements

All figures below are **conditional planning estimates**, not measured results.
Use the optimized Plan A result as baseline. Do not sum independent estimates.

| Change | Throughput estimate | Determinism / flicker estimate |
| --- | --- | --- |
| K0 supported isolation config | 0–5% mean gain if unwanted pauses occupy <=5% time; no assumed peak gain | Potential large reduction of tick/RCU-correlated tails; no hard IRQ bound |
| Plain pinned RIO kthread | Roughly parity; could be slower | No interrupt immunity; do not promise flicker reduction |
| Off-core kernel-owned prepared schedules | 0–5% peak gain to test after already optimized userspace; possibly zero/negative | Removes user-memory faults/lifetime issues; generation coherency maintained |
| Bounded IRQ/preemption-masked epochs | Peak generally unchanged; recover only time previously lost to ordinary IRQ/preemption | Ordinary local maskable handlers cannot execute in protected region; target 95–100% removal of IRQ-attributed in-epoch outliers, subject to attribution/measurement |
| Full-cycle epochs plus fixed blanked service | Costs chosen 1–5% period initially, plus protocol work; may erase any mean-rate gain | Removes interrupt-caused exposure stretching inside completed cycles; residual boundary wakeup/bus/exception tails remain |
| PCIe/QoS changes | Unknown; zero gain is plausible | May address non-IRQ edge jitter only if contention/config is actually causal |

For a concrete example, if a 1ms userspace cycle contains 10us of unwanted pauses,
eliminating them only improves useful throughput by roughly 1%. A deliberate
20us service window can make the average slower despite much better within-cycle
timing. Conversely, eliminating a 2us delay during a 10us visible exposure can
remove an approximately 20% error in that particular exposure. This is why a
small mean throughput change can substantially reduce sparkle/row banding.

Quantify image quality using exposure-duration distributions, per-row/plane
energy consistency and later photodiode/fixed-camera captures. Desired outcome
is zero software-interrupt-correlated row/plane exposure extensions within tested
masked epochs, not “zero flicker”: intended BCM modulation, low full-cycle rate,
rolling-shutter camera aliasing, jitter policy, power and panel behavior remain.
No honest numerical optical flicker-reduction percentage can be assigned before
those measurements. Report maximum observed, not guaranteed maximum, for residual
non-IRQ stalls and end-to-end cycle jitter.

Potential practical envelope: retain the demonstrated 20–25MHz in-burst rate,
move ordinary software pauses to blanked boundaries and sustain >=200 or near
1000 full cycles/s only for configurations whose pixel/control/service budget
allows it. No kernel-only claim of >25MHz or continuous >=20Mword/s follows from
this plan. Raising clock frequency requires its own electrical/protocol tests.

## 9. Test matrix and release gates

Compare identical data and scope setup:

A. Original userspace RIO.
B. Optimized Plan A on best existing standard kernel.
C. Optimized Plan A on best existing RT kernel.
D. Kernel-assisted isolation build, userspace emitter.
E. Kernel emitter without masking.
F. Same emitter with row/subcycle masking.
G. Optional full-cycle masking after safety approval.

For each: peak/long-term pixel rate, full-cycle and content rates, p50/p99/p99.9
and maximum observed gaps/cycle/service time with sample counts, CPU3 IRQ/IPI
attribution, buffer generations/repeats, OE exposure error, optical artifacts,
CPU/thermal/power, other-CPU latency, kernel errors and stop/recovery behavior.
Do not infer edge percentiles from one screenshot or the same clock used to
pace output without external validation. GPIO17-only work cannot prove RGB/OE
correctness; obtain more probes/logic analyzer before a production panel claim.

Release only after repeated short tests, >=30min loaded soak, overnight long-run
testing, intentional producer underrun/controller death/stop tests, and verified
rollback. Full-cycle masking is rejected if it breaks kernel progress or other
required devices, even if its scope waveform looks better.

## 10. Implementation order

1. Complete reusable Plan A ownership/preparation/measurement work.
2. Fix missing kernel capabilities only if unavailable in an existing kernel.
3. Build finite, blanked, optional RIO scope module and match userspace rate.
4. Compare no-mask/preempt-mask/IRQ-mask on identical short sequences.
5. Add bounded prepared-frame handoff and safe shutdown.
6. Progressively lengthen epochs; characterize the whole system at each step.
7. Adopt full-cycle masking only if safe; otherwise retain bounded row epochs.
8. Investigate PCIe-side limits only when residual gaps survive correct masking.

Keep separate bootable kernels/artifacts, source diffs, exact configuration and
a default-off module policy. No automatic output on module load or machine boot.
