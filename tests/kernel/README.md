# Heavy TX burst-4 experiment: preparation only

**No kernel/module has been built, installed, reloaded or booted.** SD backup and
verified rollback must precede installation. No live DMA registers are written.

## Provenance

- Running kernel: `6.18.54-v8-16k+`, build #2008.
- Installed rpi-update firmware revision:
  `04edf7a2c7880a792496ca209cbafb51d30e66eb`.
- Its `raspberrypi/rpi-firmware` `git_hash` identifies Linux source commit:
  `703bc4e92a9f98d797f0289bf2adb1e8b04c4bbb`.
- Files in `reference/` were downloaded from that immutable commit in
  `https://github.com/raspberrypi/linux`, preserving their basenames.
- This is a source provenance link, not yet binary-equivalence verification.
  Exact build configuration, compiler and Module.symvers remain to be obtained.
- There is no `/lib/modules/6.18.54-v8-16k+/build`. Existing 6.18.50 headers must
  NOT be used to build a replacement for the running kernel.
- The matching `bcm2712_defconfig` specifies 16 KiB pages and
  `CONFIG_LOCALVERSION="-v8-16k"`; it is a configuration starting point, not proof
  of the exact binary's build configuration. IKCONFIG is configured as a module;
  `/proc/config.gz` is currently absent.

## Source review findings

`rp1-pio.c` configures a 32-bit destination width, asks the selected channel for
its caps, and derives destination maxburst, `dma->burst_bytes`, and TX watermark
from that value. Its TX bounce path submits scatterlists through the configured
channel. `burst_bytes` also sizes RX stale-request flush allocation, unaffected
by this TX-only experiment.

`dw-axi-dmac-platform.c` copies slave configuration into the channel; descriptor
preparation encodes `config.dst_maxburst` into `CH_CTL_L_DST_MSIZE_POS`.
Four words encode as 1; eight words encode as 2. This affects the peripheral
burst, not just metadata. The separately configured AXI ARLEN/AWLEN limits remain
unchanged. Runtime hardware timing is still to be verified by testing.

**Do not extend to burst-2:** `dw-axi-dmac.h` enumerates 1,4,8,16,... words, not 2.
The current encoder maps 2 to the one-word encoding, which would not match a
naively configured two-word watermark.

Live device tree inspected through `/proc/device-tree`:
- RP1 DMA compatible: `snps,axi-dma-1.01a`, bound to `dw_axi_dmac_platform`.
- Eight channels; max burst array: `[8,8,4,4,4,4,4,4]`.
- PIO heavy names `tx0/rx0` through `tx3/rx3`, DMA specifiers 312..319.
- Light names `tx0l/rx0l` through `tx3l/rx3l`, specifiers 56..63.
- All reference the RP1 DMA node (live phandle 43).

**TX cyclic DMA is unsupported in this revision:**
`rp1_pio_sm_config_xfer_internal()` returns `-EINVAL` for cyclic TO_SM.
There is no cyclic-TX underflow path to review here. Do not run a userspace-only
cyclic-TX experiment assuming the handoff document's suggested support exists.

The driver establishes TX DMACTRL using its existing default bits plus
`8 - dst_maxburst`. Firmware GET reports additional bits (observed `0xc0000100`
versus the submitted `0x80000100`). The patch leaves that existing protocol
unchanged, changing only the derived low watermark. Independent firmware/hardware
confirmation of DMACTRL semantics remains outstanding.

## Draft patch

`heavy-tx-burst4.patch` applies to the pinned `drivers/misc/rp1-pio.c`.
`work/rp1-pio.c` is the patched review copy. Patch application was checked with
`git apply --check`; kernel compilation and runtime verification are NOT done.

Module parameter: `heavy_tx_burst4_sm`, integer, default **-1 (off)**, read-only.
Set to 0..3 to select one SM at module load/boot. Values outside 0..3 select no SM.
For its TX channel advertising an effective eight-word burst, the patch uses four
words throughout config, burst bytes (16), and watermark (4). RX, light channels,
other SMs and default-off configuration retain the existing behavior.
A one-time per-configuration log reports the actual DMA channel, requested name,
effective burst, byte size and submitted DMACTRL for the selected SM.

The existing driver uses the capped FIFO size when interpreting channel caps;
this patch is specifically reviewed for the live eight/four-word channel layout,
not for arbitrary DMA controller topologies or unjoined TX FIFO programs.
The test joins TX to give an eight-word FIFO. Do not use the option with unrelated
applications or a smaller/unjoined TX FIFO.

## Next steps / gates

1. Confirm completed SD backup and a recoverable stock boot option.
2. Acquire the full immutable source tree, exact config and build provenance.
   Prefer a full matching kernel+modules with a unique experimental release suffix
   over replacing the installed module in place. Check firmware/device-tree pairing.
3. Review patch, compile and run the source tree's checkpatch/build checks. Reject
   any configuration/vermagic/symbol mismatches. No old-header shortcut.
4. Stage a separate bootable kernel/module set with rollback; do not overwrite
   the current working set. Reboot between variants, never hot-unbind/reload PIO
   or DMA while an application is active.
5. Test the same patched kernel with parameter -1 first. Run the unchanged pin-free
   baseline (30 s, 256 KiB, three repeats), then manual GPIO scope suite.
6. On a separate boot set `rp1_pio.heavy_tx_burst4_sm=0` (verify parameter parsing
   and actual module name on that build). Ensure the test claims SM0 and the
   experiment log reports heavy channel + burst=4 + bytes=16. Verify GET DMACTRL
   low watermark=4. If it claims a different SM, stop and arrange exclusive SM0 use.
7. Repeat identical baseline suites. Light cases are controls and should not gain
   a different configuration. Stop on kernel errors or failed/no-progress runs.
8. Compare pattern-derived scope rates, gaps and submission rates separately.
   Current working baseline is `../results/20261009T204009Z-gpio/DERIVED_RATES.md`;
   its submission/scope discrepancy is accepted as an unresolved measurement issue,
   not evidence of valid fresh data. GPIO17 alone cannot prove RGB correctness.
9. Only after stable divider-4/8 A/B tests consider divider <=3, descriptor/chunk
   comparisons, targeted tracepoints or separately reviewed cyclic-TX support.

Do not claim 20 Mword/s success from submissions or free-running CLK alone.
