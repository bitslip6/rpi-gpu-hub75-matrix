# Next DMA experiments after heavy-TX burst-4

## Evidence and interpretation

- Joined PIO TX FIFO: eight 32-bit words, not 28. Twenty-eight observed pulses
  describe uninterrupted output, not an extra FIFO or DMA descriptor size.
- Heavy8/watermark0: ~7.51 Mword/s submissions at divider8, ~10.38 at divider4.
- Heavy4/watermark4: ~7.80 and ~7.98 respectively. Light remains ~6.42.
- Heavy4 produces 27–28-pulse trains at divider8, but short and long recurring
  gaps remain at divider4. Logs confirm actual heavy channel dma2chan0,
  programmed burst4/16 bytes and DMACTRL low threshold4. No new errors found.
- Pattern-derived scoped rates are working estimates per user clarification,
  not independently counted long-duration edges. Their discrepancy with
  submissions is retained, not treated as proof of a driver accounting fault.
- Individual 256KiB transfers contain 65,536 words. The matching live DMA
  block-size limit is 262,144 source elements; aligned memory width is 16 bytes.
  This transfer is one hardware LLI in the inspected preparation path, not
  dozens of 28-word LLIs. Thus recurrent few-word gaps are not ordinary buffer
  completion/restart events.

## Important additional hardware evidence

Raspberry Pi's official *RP1 Peripherals* PDF, chapter 9, printed page 90:
https://datasheets.raspberrypi.com/rp1/rp1-peripherals.pdf

- Heavy hardware channels (documented as channels 1/2, Linux indexes 0/1) have
  eight AXI beats of internal storage; other channels have four.
- AXI master width is 128 bits. Eight full-width beats represent 128 bytes or
  32 32-bit PIO words, distinct from the PIO FIFO.
- Outstanding reads are limited by space in that channel's internal FIFO.
- Typical per-channel read bandwidth is stated as 500–600 Mbit/s (62.5–75 MB/s),
  dependent on PCIe round-trip latency. This is not a guaranteed ceiling, but
  the 80 MB/s fresh-word target exceeds that published typical range.
- DMA core is configured at 100 MHz, distinct from PIO clk_sys=200 MHz.
- Chapter 2 describes interconnect/master shims and QoS/statistics capabilities;
  concrete register definitions and RP1 support must be verified before use.

The proximity of 28 pulses to 32 words of internal DMA storage makes source-read
refill/pipeline behavior a credible hypothesis, NOT proof that each gap is a
128-byte boundary. FIFO occupancy, pipelining, DREQ and alignment can all matter.

## First priority: source-side refill, not bigger userspace buffers

In `dw_axi_dma_set_hw_desc()`:

- Aligned TX memory width is selected as 16 bytes from RP1 data-width=4.
- Source MSIZE is hardcoded via `axi_dma_encode_msize(16)`: a 16-transfer
  grouping, nominally 256 bytes at that width, before AXI caps/FIFO constraints.
- Destination width is four bytes; heavy4 destination MSIZE is four transfers,
  only 16 bytes. Source and destination burst counts do not have equal byte size.
- `config.src_maxburst` from a PIO-only patch would NOT override the hardcoded
  memory-side MSIZE in the inspected TX descriptor path.

Proposed scoped/default-off DMA-engine controls, only for the selected RP1 heavy
channel and PIO TX destination:

1. Log descriptor parameters once: source/destination width, both MSIZE fields,
   raw ARLEN/AWLEN values/enables, source alignment, byte length, BLOCK_TS,
   number of LLIs, channel/priority/handshake and transfer direction.
2. Hold peripheral burst4/watermark4 fixed. Compare source MSIZE=16 (baseline),
   8 (128-byte grouping), and 4 (64-byte grouping), keeping source width 128-bit.
   Test whether smaller eligible read groups start earlier or larger groups
   amortize latency better. Neither direction is guaranteed to win.
3. Independently audit and test AXI read-length encoding. Header constants use
   zero-based AXI encodings (8 beats -> 7), while the current driver copies the
   DT value 8 directly into ARLEN and AWLEN fields. Verify RP1 semantics before
   calling this a bug. If conventional, raw8 means a nine-beat cap, not eight.
   Test an explicit eight-beat read cap (raw7) and four-beat cap (raw3) with the
   peripheral settings unchanged. Log the exact descriptor bits. Do not blindly
   subtract one globally or change DT caps: caps also select heavy/light behavior
   and determine the PIO watermark.
4. Only after read-side tests, examine a separate explicit AXI write cap aligned
   with peripheral burst4. An AXI cap is a maximum, not a request to ignore DREQ;
   it is not the same field/unit as the memory-side MSIZE.

These experiments do not increase physical FIFO capacity. Their purpose is to
change read eligibility, request granularity and pipelining across PCIe.

## Other candidates, in priority order

### Internal arbitration, prefetch and outstanding-read policy

Inspect documented RP1/Synopsys controls governing read issue, outstanding
transactions, internal FIFO scheduling and source/destination arbitration. The
best outcome would be issuing another memory read while buffered words are still
being drained, rather than waiting for a nearly empty pipeline. Do not invent
register fields or assume hardware FIFO depth can be enlarged. Read/trace only
supported counters; never direct /dev/mem pokes.

### One-word peripheral burst / watermark7, as a diagnostic

One word has a valid MSIZE encoding; two words do not. Heavy1/watermark7 is a
possible separately reviewed paired experiment. It requests earliest but needs
20 million handshakes/s for 20 Mword/s and may be slower. Heavy4 already lost
throughput at divider4, so smaller peripheral bursts are not the leading bet.
Never raise watermark for an unchanged eight-word burst.

### Channel priority / AXI QoS

The live priority array is 0..7 and the selected heavy channel is index0. Verify
priority semantics and other active channels before changing. Priority helps
only if arbitration is actually delaying this channel; it does not eliminate an
uncontended PCIe round trip. QoS must be supported end-to-end. Scope it to the
experiment, with rollback; do not globally starve other peripherals.

### RP1-local SRAM staging: strongest architectural fallback

A driver-managed ring in reserved RP1 shared SRAM could decouple host-memory
read latency from PIO feeding:

    host upload -> owned SRAM slots -> local SRAM-to-PIO DMA

First verify/reserve memory through supported firmware/kernel ownership APIs:
RP1 firmware may already use SRAM. A static, reserved SRAM-source test could
separate source PCIe-read latency from local handshake costs, but repeating data
would be a diagnostic only, not fresh-word success. A subsequent fresh-data ring
needs bounded producer/consumer ownership, no stale replay, sufficient upload
bandwidth, posted-write ordering/visibility, and safe underrun termination.
Do not use two independent DMA channels to write the same PIO FIFO: ordering is
not guaranteed. Two channels could serve different stages only with explicit
ownership/synchronization.

## Lower-priority or non-solutions for these short periodic gaps

- Larger userspace chunks, zero-copy host rings, cyclic/LLI chaining and IRQ
  tuning can help descriptor-scale gaps, not inherently a mid-LLI 28-word refill
  issue. Current PIO driver rejects TX cyclic DMA; supporting it is separate work.
- Faster PIO consumption or clock-only output cannot supply missing words.
- CPU FIFO polling over PCIe and printk at burst frequency perturb the path and
  cannot diagnose 100ns gaps reliably. Use one-time config logs and aggregated
  counters, plus scope evidence.

## Timing budget and decision gate

At nominal divider8 (8.33 Mword/s), four FIFO words provide 480ns of headroom;
at divider4 (16.67 Mword/s), 240ns; at the eventual 20 Mword/s, only 200ns.
A recurring 700–800ns source-read pause cannot be hidden by the eight-word PIO
FIFO alone (400ns total at 20 Mword/s). It must be overlapped with DMA internal
buffered data, shortened, or isolated behind local staging.

Keep the same test/PIO program/chunk/pins for each A/B. Compare per-pattern gap
and scope-derived sustained rate separately from submission throughput; controls
and safe cleanup remain mandatory. Improvements do not establish fresh RGB data
correctness with only GPIO17 probed. If source tuning cannot meet average feed
bandwidth and worst-case refill timing, report the measured limit and prefer
local staging/another hardware data path over more userspace-buffer changes.
