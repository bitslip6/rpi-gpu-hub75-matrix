#ifndef H75_WEIGHTED_RIO_H
#define H75_WEIGHTED_RIO_H

#include "weighted_bcm.h"
#include <stdatomic.h>

/* Internal Pi 5 RIO scanner. Caller owns GPIO configuration, exclusive GPIO
 * lock, SPSC reservations and lifetime. Nothing here opens devices, changes
 * scheduling, locks process memory or installs signals. Single scan-thread use.
 * Initialize/destroy only while blank; zero-initialize before init.
 *
 * Encoder/queue storage stays compact plane-major. Prepare a NEW held frame
 * once into this private, cache-line-aligned staging buffer in scan order.
 * Every pixel word contains address, OE and preserved non-HUB75 output bits.
 * Repeat cycles do not copy or touch the encoder LUT/image. This adds one
 * uint32_t per encoded word (not expanded clock-high/low pairs).
 */
typedef struct {
    uint32_t blank_address, source_word; /* offset into encoder's plane-major frame */
    size_t words_offset;                 /* offset into scan-order word buffer */
    uint64_t exposure_ticks;
} h75_weighted_rio_step;

typedef struct {
    volatile uint32_t *out, *set, *clear, *in;
    const volatile atomic_bool *run_flag;
    bool run_value, ready, pio_oe, plane_major, pio_desync_detected;
    uint32_t width, rows, bits, steps;
    size_t word_count;
    uint64_t counter_hz, pio_margin_ticks;
    uint64_t pio_check_max_ticks, pio_check_mid_ticks, pio_check_guard_ticks;
    uint32_t *words;
    uint32_t blank_addresses[32];
    h75_weighted_rio_step schedule[H75_WEIGHTED_MAX_SCHEDULE_STEPS];
} h75_weighted_rio;

/* Pure integer duration conversion, rounding UP to counter ticks. Validates
 * bits 1..11, positive uint32 nanoseconds and counter frequency 1..UINT32_MAX.
 * No pulse-timing guarantee: MMIO, counter granularity and Linux preemption
 * add overhead. Exposed separately for hardware-free arithmetic tests. */
h75_status h75_weighted_rio_ticks(uint32_t bits, uint32_t lsb_ns, uint64_t counter_hz,
                                 uint64_t ticks[11]);

/* rio_out points at RIO Out, not the peripheral mapping base. Pi != 5 returns
 * UNSUPPORTED before touching registers. Production addresses use
 * h75_weighted_row_to_address (direct by default, with board wiring/explicit
 * offset overrides preserved). Width must be divisible by 16.
 * Stop is requested when *run_flag != run_value; polarity supports both entry
 * points without callbacks in the scan loop. Init allocates and pre-touches
 * staging pages and snapshots unowned output bits. No GPIO writes on success. */
h75_status h75_weighted_rio_init(h75_weighted_rio *scan, const hub75_display_t *display,
                                int pi_model, volatile uint32_t *rio_out,
                                const uint32_t *addresses,
                                const volatile atomic_bool *run_flag, bool run_value);
/* Direct-scan variant: builds schedule and snapshots unowned RIO output bits
 * without allocating a private staging buffer. Caller supplies pre-staged
 * 64-byte-aligned scan-order buffers (with >=32 trailing prefetch words) to
 * h75_weighted_rio_cycle_prepared(). */
h75_status h75_weighted_rio_init_direct(h75_weighted_rio *scan, const hub75_display_t *display,
                                       int pi_model, volatile uint32_t *rio_out,
                                       const uint32_t *addresses,
                                       const volatile atomic_bool *run_flag, bool run_value,
                                       uint32_t *blank_addresses_out);
/* Prepare only at a full-cycle boundary while blank, with immutable held input.
 * Checks capacity/data-only words before marking ready. Errors leave OE blank.
 * Do not call again for a repeated held frame. */
h75_status h75_weighted_rio_prepare(h75_weighted_rio *scan,
                                   const uint32_t *planes, size_t words);
/* Call ONLY at a complete-cycle boundary (or startup), with a >=2-slot queue
 * of compact weighted planes. Acquire a first frame, or replace the held lease
 * only if a successor is published. Prepare only on adoption; otherwise repeat
 * the existing staging. TIMEOUT means no lease yet (startup or the transient
 * head-publication/sem_post gap); retry without reading any released slot.
 * The caller retains *held until a later boundary or blanked shutdown, then
 * commits it once. Private staging remains valid across acquisition retries. */
h75_status h75_weighted_rio_frame_begin(h75_weighted_rio *scan, spsc_semring_t *queue,
                                       const uint32_t **held, long timeout_ms);

/* One FULL cycle: all row/plane pairs, in the order selected at init.
 * LSB-first within each row (row-major) or across rows (plane-major).
 * Pixel kernel is unrolled,
 * sequential loads + two Out stores per pixel, with no data-dependent branch,
 * timer, stop polling, allocation, lookup or function pointer call per pixel.
 * While exposing, preload the next plane in eight-pixel bursts, retaining the
 * CURRENT address/OE and preserved pins. Counter/stop checks are BETWEEN bursts.
 * Short/expired exposures finish before any remaining shift proceeds blank.
 * An adaptive burst-cost margin avoids starting bursts close to the deadline;
 * this is best-effort Linux timing, not a hard real-time exposure guarantee.
 * Stop is checked between illuminated bursts, at plane boundaries and during
 * waits. Returns CANCELLED for partial cycles; OK only after all rows/planes.
 * Always drains the final exposure and blanks before returning: no shifting or
 * exposure from another frame crosses the complete-cycle ownership boundary. */
h75_status h75_weighted_rio_cycle(h75_weighted_rio *scan);
/* Scan an externally owned, pre-staged scan-order word buffer (e.g., from
 * rio_scan_pool) without copying into scan->words. */
h75_status h75_weighted_rio_cycle_prepared(h75_weighted_rio *scan, const uint32_t *words);
/* Enable/disable hardware PIO-timed PIN_OE mode (Pi 5 RP1). When enabled,
 * LATCH falling edge triggers the PIO one-shot OE pulse, RIO keeps OE=1
 * (blank) in its output register, and the scanner waits for hardware PIN_OE
 * to return HIGH via RIO->In before changing row addresses. */
void h75_weighted_rio_set_pio_oe(h75_weighted_rio *scan, bool enabled);
void h75_weighted_rio_blank(h75_weighted_rio *scan);
void h75_weighted_rio_destroy(h75_weighted_rio *scan);

#endif
